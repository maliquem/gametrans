use crate::prefilter::CandidateBox;
use anyhow::{Context, Result, anyhow};
use gt_core::TextBBox;
use image::{RgbaImage, imageops};
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};

/// Configuration for Stage 1 Local PaddleOCR ONNX (zero-token CJK + Latin + vertical text).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PaddleOcrConfig {
    pub ort_dylib_path: Option<PathBuf>,
    pub det_model_path: Option<PathBuf>,
    pub rec_model_path: Option<PathBuf>,
    pub dict_path: Option<PathBuf>,
    /// Minimum mean confidence to accept Stage 1 without escalating to Stage 2 Vision.
    pub min_accept_confidence: f32,
}

impl Default for PaddleOcrConfig {
    fn default() -> Self {
        let base = default_ocr_models_dir();
        Self {
            ort_dylib_path: find_ort_dylib(&base),
            det_model_path: existing_file(base.join("ch_PP-OCRv4_det_infer.onnx")),
            rec_model_path: existing_file(base.join("japan_PP-OCRv4_rec_infer.onnx"))
                .or_else(|| existing_file(base.join("ch_PP-OCRv4_rec_infer.onnx"))),
            dict_path: existing_file(base.join("japan_dict.txt"))
                .or_else(|| existing_file(base.join("ppocr_keys_v1.txt"))),
            min_accept_confidence: 0.82,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PaddleRuntimeStatus {
    pub ort_dll_available: bool,
    pub ort_dll_path: Option<String>,
    pub det_model_ready: bool,
    pub rec_model_ready: bool,
    pub dict_ready: bool,
    pub ready_for_stage1: bool,
    pub models_dir: String,
    pub hint: String,
}

pub fn default_ocr_models_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        PathBuf::from(local).join("gametrans").join("ocr_models")
    } else {
        PathBuf::from(".gametrans").join("ocr_models")
    }
}

fn existing_file(p: PathBuf) -> Option<PathBuf> {
    if p.is_file() { Some(p) } else { None }
}

fn find_ort_dylib(models_dir: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let candidates = [
        models_dir.join("onnxruntime.dll"),
        models_dir
            .parent()
            .unwrap_or(models_dir)
            .join("ort")
            .join("onnxruntime.dll"),
    ];
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
    }
    // Bare name: Windows resolves it via the standard DLL search (e.g. System32's onnxruntime.dll).
    let bare = PathBuf::from("onnxruntime.dll");
    unsafe { libloading::Library::new(&bare) }.ok().map(|_| bare)
}

/// Probe whether dynamic `onnxruntime.dll` (loaded via C ABI `OrtGetApiBase` with zero MSVC link bloat)
/// and PaddleOCR v4 ONNX models are present locally.
pub fn probe_paddle_runtime(cfg: &PaddleOcrConfig) -> PaddleRuntimeStatus {
    let mut ort_ok = false;
    let ort_path_str = cfg
        .ort_dylib_path
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned());

    if let Some(ref dll_path) = cfg.ort_dylib_path {
        unsafe {
            if let Ok(lib) = libloading::Library::new(dll_path) {
                let sym: Result<libloading::Symbol<unsafe extern "system" fn() -> *const c_void>, _> =
                    lib.get(b"OrtGetApiBase\0");
                if sym.is_ok() {
                    ort_ok = true;
                }
            }
        }
    }

    let det_ok = cfg.det_model_path.as_ref().is_some_and(|p| p.is_file());
    let rec_ok = cfg.rec_model_path.as_ref().is_some_and(|p| p.is_file());
    let dict_ok = cfg.dict_path.as_ref().is_some_and(|p| p.is_file());
    // Stage 1 ONNX can run with `rec.onnx` + `dict` + `onnxruntime.dll` (using Stage 0 boxes when det.onnx absent, or DBNet det.onnx when present).
    let ready = ort_ok && rec_ok && dict_ok;

    let models_dir = default_ocr_models_dir();
    let hint = if ready {
        "Stage 1 PaddleOCR ONNX local pronto (0 tokens).".into()
    } else {
        format!(
            "Estágio 0 (pré-filtro 0-token) + Estágio 2 (Qwen VL / Gemini Vision) ativos. Para habilitar Estágio 1 PaddleOCR local 0-token, coloque onnxruntime.dll + ch_PP-OCRv4_det_infer.onnx (opcional) + japan_PP-OCRv4_rec_infer.onnx + japan_dict.txt em {}.",
            models_dir.display()
        )
    };

    PaddleRuntimeStatus {
        ort_dll_available: ort_ok,
        ort_dll_path: ort_path_str,
        det_model_ready: det_ok,
        rec_model_ready: rec_ok,
        dict_ready: dict_ok,
        ready_for_stage1: ready,
        models_dir: models_dir.to_string_lossy().into_owned(),
        hint,
    }
}

/// Live Stage 1 Local PaddleOCR ONNX inference engine (dynamically loaded `onnxruntime.dll` via `ort`).
pub struct PaddleOnnxEngine {
    _env: ort::environment::Environment,
    det_session: Option<Session>,
    rec_session: Session,
    dict: Vec<String>,
}

impl PaddleOnnxEngine {
    /// Load ONNX Runtime dynamically from `cfg.ort_dylib_path` and commit PaddleOCR `rec.onnx` (+ optional `det.onnx`).
    pub fn load(cfg: &PaddleOcrConfig) -> Result<Self> {
        let dll = cfg
            .ort_dylib_path
            .as_ref()
            .ok_or_else(|| anyhow!("missing onnxruntime.dll path"))?;
        let rec_path = cfg
            .rec_model_path
            .as_ref()
            .ok_or_else(|| anyhow!("missing PaddleOCR rec .onnx model path"))?;
        let dict_path = cfg
            .dict_path
            .as_ref()
            .ok_or_else(|| anyhow!("missing PaddleOCR dictionary path"))?;

        let env = ort::init_from(dll)
            .map_err(|e| anyhow!("ort::init_from({}) failed: {e}", dll.display()))?
            .build()
            .map_err(|e| anyhow!("building ORT environment: {e}"))?;

        let det_session = if let Some(ref det_p) = cfg.det_model_path
            && det_p.is_file()
        {
            Some(
                Session::builder(&env)
                    .map_err(|e| anyhow!("ORT det builder: {e}"))?
                    .commit_from_file(det_p)
                    .map_err(|e| anyhow!("loading det model {}: {e}", det_p.display()))?,
            )
        } else {
            None
        };

        let rec_session = Session::builder(&env)
            .map_err(|e| anyhow!("ORT rec builder: {e}"))?
            .commit_from_file(rec_path)
            .map_err(|e| anyhow!("loading rec model {}: {e}", rec_path.display()))?;

        let dict = load_paddle_dict(dict_path)?;
        Ok(Self {
            _env: env,
            det_session,
            rec_session,
            dict,
        })
    }

    /// Run DBNet text detection (if `det.onnx` loaded) followed by SVTR/CRNN recognition + CTC decoding
    /// with automatic 90° CCW vertical CJK rotation on every detected text box!
    pub fn run_image(
        &mut self,
        img: &RgbaImage,
        fallback_boxes: &[CandidateBox],
    ) -> Result<Vec<TextBBox>> {
        let boxes = if self.det_session.is_some() {
            match self.detect_dbnet_boxes(img) {
                Ok(found) if !found.is_empty() => found,
                _ => fallback_boxes.to_vec(),
            }
        } else {
            fallback_boxes.to_vec()
        };

        let mut results = Vec::new();
        for b in &boxes {
            let crop = imageops::crop_imm(img, b.x, b.y, b.w.max(1), b.h.max(1)).to_image();
            let (tensor_data, th, tw) = prepare_rec_tensor_nchw(&crop, b.vertical);
            let input_tensor = Tensor::from_array(([1usize, 3, th, tw], tensor_data))
                .map_err(|e| anyhow!("creating ORT rec tensor: {e}"))?;
            let outputs = self
                .rec_session
                .run(ort::inputs![input_tensor])
                .map_err(|e| anyhow!("running PaddleOCR rec session: {e}"))?;
            let (shape, logits) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("extracting rec logits: {e}"))?;
            if shape.len() >= 3 {
                let timesteps = shape[1] as usize;
                let vocab = shape[2] as usize;
                let (text, conf) = ctc_greedy_decode(logits, timesteps, vocab, &self.dict);
                if !text.trim().is_empty() {
                    results.push(TextBBox {
                        x: b.x,
                        y: b.y,
                        w: b.w,
                        h: b.h,
                        text: text.trim().to_string(),
                        confidence: conf,
                        vertical: b.vertical,
                    });
                }
            }
        }
        Ok(results)
    }

    /// Pure-Rust DBNet preprocessing + probability-map connected-component box extraction.
    fn detect_dbnet_boxes(&mut self, img: &RgbaImage) -> Result<Vec<CandidateBox>> {
        let Some(ref mut det) = self.det_session else {
            return Ok(vec![]);
        };
        let orig_w = img.width();
        let orig_h = img.height();
        let det_w = ((orig_w.clamp(32, 960) + 31) / 32) * 32;
        let det_h = ((orig_h.clamp(32, 960) + 31) / 32) * 32;
        let resized = imageops::resize(img, det_w, det_h, imageops::FilterType::Triangle);

        let plane = (det_w * det_h) as usize;
        let mut data = vec![0.0f32; 3 * plane];
        // ImageNet mean/std used by PaddleOCR DBNet
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const STD: [f32; 3] = [0.229, 0.224, 0.225];
        for y in 0..det_h {
            for x in 0..det_w {
                let p = resized.get_pixel(x, y);
                let idx = (y * det_w + x) as usize;
                data[idx] = (p[0] as f32 / 255.0 - MEAN[0]) / STD[0];
                data[plane + idx] = (p[1] as f32 / 255.0 - MEAN[1]) / STD[1];
                data[2 * plane + idx] = (p[2] as f32 / 255.0 - MEAN[2]) / STD[2];
            }
        }

        let tensor = Tensor::from_array(([1usize, 3, det_h as usize, det_w as usize], data))
            .map_err(|e| anyhow!("creating ORT det tensor: {e}"))?;
        let outputs = det
            .run(ort::inputs![tensor])
            .map_err(|e| anyhow!("running PaddleOCR det session: {e}"))?;
        let (shape, probs) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("extracting DBNet prob map: {e}"))?;
        if shape.len() < 4 {
            return Ok(vec![]);
        }
        let ph = shape[2] as usize;
        let pw = shape[3] as usize;
        Ok(extract_boxes_from_dbnet_map(probs, pw, ph, orig_w, orig_h, 0.30))
    }
}

/// DBNet predicts a shrunk text kernel; PaddleOCR grows it back by `area * ratio / perimeter`.
const DBNET_UNCLIP_RATIO: f32 = 1.5;

/// Extract unclipped bounding boxes from a DBNet `[ph, pw]` probability map (pure Rust, unit-testable!).
pub fn extract_boxes_from_dbnet_map(
    probs: &[f32],
    pw: usize,
    ph: usize,
    orig_w: u32,
    orig_h: u32,
    threshold: f32,
) -> Vec<CandidateBox> {
    if pw == 0 || ph == 0 || probs.len() < pw * ph {
        return vec![];
    }
    let mut visited = vec![false; pw * ph];
    let mut stack = Vec::new();
    let mut out = Vec::new();
    let sx = orig_w as f32 / pw as f32;
    let sy = orig_h as f32 / ph as f32;

    for y in 0..ph {
        for x in 0..pw {
            let idx = y * pw + x;
            if probs[idx] < threshold || visited[idx] {
                continue;
            }
            visited[idx] = true;
            stack.push((x, y));
            let (mut min_x, mut min_y, mut max_x, mut max_y) = (x, y, x, y);
            let mut sum_p = 0.0f32;
            let mut cnt = 0usize;

            while let Some((cx, cy)) = stack.pop() {
                cnt += 1;
                sum_p += probs[cy * pw + cx];
                min_x = min_x.min(cx);
                min_y = min_y.min(cy);
                max_x = max_x.max(cx);
                max_y = max_y.max(cy);

                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx >= 0 && nx < pw as isize && ny >= 0 && ny < ph as isize {
                        let nidx = ny as usize * pw + nx as usize;
                        if probs[nidx] >= threshold && !visited[nidx] {
                            visited[nidx] = true;
                            stack.push((nx as usize, ny as usize));
                        }
                    }
                }
            }

            if cnt < 6 {
                continue;
            }
            let kw = (max_x - min_x + 1) as f32;
            let kh = (max_y - min_y + 1) as f32;
            let grow = kw * kh * DBNET_UNCLIP_RATIO / (2.0 * (kw + kh));
            // Negative floats saturate to 0 in the `as u32` casts.
            let bx0 = ((min_x as f32 - grow) * sx).floor() as u32;
            let by0 = ((min_y as f32 - grow) * sy).floor() as u32;
            let bx1 = ((((max_x + 1) as f32 + grow) * sx).ceil() as u32).min(orig_w);
            let by1 = ((((max_y + 1) as f32 + grow) * sy).ceil() as u32).min(orig_h);
            let bw = bx1.saturating_sub(bx0);
            let bh = by1.saturating_sub(by0);
            if bw >= 8 && bh >= 8 {
                out.push(CandidateBox {
                    x: bx0,
                    y: by0,
                    w: bw,
                    h: bh,
                    // Aspect of the kernel: growing evens out the sides and would hide 2-char columns.
                    vertical: kh * sy > 2.0 * kw * sx && bh >= 24,
                    edge_density: sum_p / cnt as f32,
                });
            }
        }
    }
    out.sort_by_key(|b| (b.y / 16, b.x));
    out
}

/// Pure-Rust PaddleOCR SVTR/CRNN tensor preparation:
/// - Automatically rotates vertical CJK text boxes 90° counter-clockwise before recognition.
/// - Resizes height to 48px preserving aspect ratio and normalizes RGB to `[-1.0, 1.0]` NCHW float32.
pub fn prepare_rec_tensor_nchw(crop: &RgbaImage, is_vertical: bool) -> (Vec<f32>, usize, usize) {
    let oriented = if is_vertical && crop.height() > crop.width() {
        imageops::rotate270(crop)
    } else {
        crop.clone()
    };

    let target_h = 48u32;
    let ratio = oriented.width() as f32 / oriented.height().max(1) as f32;
    let target_w = ((target_h as f32 * ratio).ceil() as u32).clamp(16, 640);
    let resized = imageops::resize(&oriented, target_w, target_h, imageops::FilterType::Triangle);

    let plane = (target_w * target_h) as usize;
    let mut tensor = vec![0.0f32; 3 * plane];
    for y in 0..target_h {
        for x in 0..target_w {
            let p = resized.get_pixel(x, y);
            let idx = (y * target_w + x) as usize;
            tensor[idx] = (p[0] as f32 / 127.5) - 1.0;
            tensor[plane + idx] = (p[1] as f32 / 127.5) - 1.0;
            tensor[2 * plane + idx] = (p[2] as f32 / 127.5) - 1.0;
        }
    }
    (tensor, target_h as usize, target_w as usize)
}

/// Pure-Rust CTC greedy decoder for PaddleOCR `rec_infer.onnx` logits (`[timesteps, vocab_size]`).
pub fn ctc_greedy_decode(
    logits: &[f32],
    timesteps: usize,
    vocab_size: usize,
    dict: &[String],
) -> (String, f32) {
    if timesteps == 0 || vocab_size == 0 || logits.len() < timesteps * vocab_size {
        return (String::new(), 0.0);
    }
    let mut text = String::new();
    let mut prev_idx: usize = 0;
    let mut conf_sum = 0.0f32;
    let mut char_cnt = 0usize;

    for t in 0..timesteps {
        let row = &logits[t * vocab_size..(t + 1) * vocab_size];
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        if best_i != 0 && best_i != prev_idx {
            // PaddleOCR v4 rec already ends in softmax: a second softmax drives confidence to ~1/vocab.
            let already_probs =
                row.iter().all(|&v| v >= 0.0) && (row.iter().sum::<f32>() - 1.0).abs() < 0.05;
            let prob = if already_probs {
                best_v.clamp(0.0, 1.0)
            } else {
                // Skip NaN/inf: a NaN sum would make `max(1.0)` report full confidence.
                let sum_exp: f32 =
                    row.iter().filter(|v| v.is_finite()).map(|&v| (v - best_v).exp()).sum();
                1.0 / sum_exp.max(1.0)
            };
            if let Some(ch) = dict.get(best_i - 1) {
                text.push_str(ch);
                conf_sum += prob;
                char_cnt += 1;
            }
        }
        prev_idx = best_i;
    }

    let mean_conf = if char_cnt > 0 {
        conf_sum / char_cnt as f32
    } else {
        0.0
    };
    (text, mean_conf)
}

/// Load a PaddleOCR character dictionary file (one token per line + trailing space).
pub fn load_paddle_dict(path: &Path) -> Result<Vec<String>> {
    let raw = fs::read_to_string(path).with_context(|| format!("reading OCR dict {}", path.display()))?;
    let mut dict: Vec<String> = raw
        .lines()
        .map(|l| l.trim_end_matches('\r').to_string())
        .collect();
    dict.push(" ".into());
    Ok(dict)
}

/// Optional external local PaddleOCR CLI bridge (e.g. `paddleocr` or `rapidocr-cli`) when ONNX models
/// are managed externally and the user sets `GAMETRANS_STAGE1_OCR_CMD`.
pub fn try_stage1_external_paddle(
    png_path: &Path,
    candidates: &[CandidateBox],
) -> Result<Option<Vec<TextBBox>>> {
    let Ok(cmd_str) = std::env::var("GAMETRANS_STAGE1_OCR_CMD") else {
        return Ok(None);
    };
    if cmd_str.trim().is_empty() {
        return Ok(None);
    }
    let output = std::process::Command::new(cmd_str.trim())
        .arg(png_path)
        .output()
        .with_context(|| format!("invoking GAMETRANS_STAGE1_OCR_CMD on {}", png_path.display()))?;
    if !output.status.success() {
        return Err(anyhow!(
            "Stage 1 OCR command failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let parsed: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    let mut boxes = Vec::new();
    if let Some(arr) = parsed.as_array() {
        for item in arr {
            let text = item["text"].as_str().unwrap_or("").trim().to_string();
            let conf = item["confidence"].as_f64().unwrap_or(0.0) as f32;
            let x = item["x"].as_u64().unwrap_or(0) as u32;
            let y = item["y"].as_u64().unwrap_or(0) as u32;
            let w = item["w"].as_u64().unwrap_or(0) as u32;
            let h = item["h"].as_u64().unwrap_or(0) as u32;
            let vertical = item["vertical"]
                .as_bool()
                .unwrap_or_else(|| h > w.saturating_mul(2));
            if !text.is_empty() {
                boxes.push(TextBBox {
                    x,
                    y,
                    w,
                    h,
                    text,
                    confidence: conf,
                    vertical,
                });
            }
        }
    } else if let Some(text) = parsed["text"].as_str() {
        let conf = parsed["confidence"].as_f64().unwrap_or(0.0) as f32;
        let first = candidates.first();
        if !text.trim().is_empty() {
            boxes.push(TextBBox {
                x: first.map(|b| b.x).unwrap_or(0),
                y: first.map(|b| b.y).unwrap_or(0),
                w: first.map(|b| b.w).unwrap_or(0),
                h: first.map(|b| b.h).unwrap_or(0),
                text: text.trim().to_string(),
                confidence: conf,
                vertical: first.map(|b| b.vertical).unwrap_or(false),
            });
        }
    }
    Ok(Some(boxes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dict() -> Vec<String> {
        vec!["あ".into(), "い".into()]
    }

    #[test]
    fn ctc_keeps_confidence_when_rows_are_already_probabilities() {
        // blank, あ, い — each row sums to 1 (PaddleOCR v4 softmax output).
        let probs = [0.03, 0.95, 0.02, 0.02, 0.03, 0.95];
        let (text, conf) = ctc_greedy_decode(&probs, 2, 3, &dict());
        assert_eq!(text, "あい");
        assert!((conf - 0.95).abs() < 1e-4, "conf={conf}");
    }

    #[test]
    fn ctc_applies_softmax_to_raw_logits() {
        let logits = [0.0, 5.0, 0.0, 0.0, 0.0, 5.0];
        let (text, conf) = ctc_greedy_decode(&logits, 2, 3, &dict());
        assert_eq!(text, "あい");
        let expected = 1.0 / (1.0 + 2.0 * (-5.0f32).exp());
        assert!((conf - expected).abs() < 1e-4, "conf={conf}");
    }

    #[test]
    fn ctc_nan_in_row_does_not_report_full_confidence() {
        let logits = [0.0, 5.0, f32::NAN];
        let (_, conf) = ctc_greedy_decode(&logits, 1, 3, &dict());
        assert!(conf < 1.0, "conf={conf}");
    }

    #[test]
    fn ort_dylib_found_through_windows_dll_search() {
        let system = Path::new(r"C:\Windows\System32\onnxruntime.dll");
        if std::env::var_os("ORT_DYLIB_PATH").is_some() || !system.is_file() {
            return; // only meaningful on a machine whose sole runtime is System32's
        }
        let empty = tempfile::tempdir().unwrap();
        assert_eq!(find_ort_dylib(empty.path()), Some(PathBuf::from("onnxruntime.dll")));
    }
}
