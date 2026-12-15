use gt_core::{Scene, Step1Fidelity, Step2Localization, TargetLang};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use unicode_segmentation::UnicodeSegmentation;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpeakerVitality {
    pub speaker_id: String,
    pub line_count: usize,
    pub total_words: usize,
    pub unique_words: usize,
    pub lexical_diversity_ttr: f64,
    /// Length-invariant Moving-Average Type-Token Ratio (100-word sliding window).
    #[serde(default)]
    pub mattr_100: f64,
    pub avg_words_per_line: f64,
    pub std_dev_words: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MoodRhythmStats {
    pub mood: String,
    pub line_count: usize,
    pub avg_words: f64,
    pub std_dev_words: f64,
}

/// Blinded sample for the "Removed-Label Voice Test" (cross-scene writer audit).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlindedVoiceSample {
    pub anonymous_slot: String,
    pub true_speaker_id: String,
    pub sample_lines: Vec<String>,
}

/// 0-token global anti-monotony & literary vitality report.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VitalityReport {
    pub target_lang: TargetLang,
    pub total_translated_lines: usize,
    pub speaker_stats: Vec<SpeakerVitality>,
    pub mood_rhythm: Vec<MoodRhythmStats>,
    pub top_repeated_trigrams: Vec<(String, usize)>,
    pub monotony_alerts: Vec<String>,
    pub blinded_voice_test: Vec<BlindedVoiceSample>,
}

pub fn compute_vitality_report(
    scenes: &[Scene],
    step1_map: &BTreeMap<String, Step1Fidelity>,
    step2_map: &BTreeMap<String, Step2Localization>,
    lang: TargetLang,
) -> VitalityReport {
    let mut speaker_lines: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut mood_lengths: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut trigram_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_translated_lines = 0usize;

    for sc in scenes {
        let Some(s2) = step2_map.get(&sc.id) else {
            continue;
        };
        let mood = step1_map
            .get(&sc.id)
            .map(|s1| s1.tone_profile.clone())
            .unwrap_or_else(|| sc.category.as_str().to_string());

        for line in &sc.lines {
            let Some(txt) = s2.lines.get(&line.line_id) else {
                continue;
            };
            total_translated_lines += 1;
            let clean_txt = crate::lint::strip_tags(txt);
            let words: Vec<String> = clean_txt
                .unicode_words()
                .map(|w| w.to_lowercase())
                .collect();
            mood_lengths
                .entry(mood.clone())
                .or_default()
                .push(words.len() as f64);

            for win in words.windows(3) {
                let tri = format!("{} {} {}", win[0], win[1], win[2]);
                *trigram_counts.entry(tri).or_insert(0) += 1;
            }
            if let Some(sp) = &line.speaker_id {
                speaker_lines
                    .entry(sp.clone())
                    .or_default()
                    .push(txt.clone());
            }
        }
    }

    let mut speaker_stats = Vec::new();
    let mut blinded_voice_test = Vec::new();
    let mut monotony_alerts = Vec::new();

    for (idx, (sp, lines)) in speaker_lines.iter().enumerate() {
        let mut all_words = Vec::new();
        let mut lens = Vec::new();
        for l in lines {
            let clean = crate::lint::strip_tags(l);
            let ws: Vec<String> = clean.unicode_words().map(|w| w.to_lowercase()).collect();
            lens.push(ws.len() as f64);
            all_words.extend(ws);
        }
        let uniq: BTreeSet<&str> = all_words.iter().map(|s| s.as_str()).collect();
        let ttr = if all_words.is_empty() {
            0.0
        } else {
            uniq.len() as f64 / all_words.len() as f64
        };
        let mattr = compute_mattr(&all_words, 100);
        let (avg, sd) = mean_and_stddev(&lens);
        if lines.len() >= 15 && mattr < 0.38 {
            monotony_alerts.push(format!(
                "Speaker '{sp}' shows low lexical diversity (MATTR-100={mattr:.2}, TTR={ttr:.2} over {} lines)",
                lines.len()
            ));
        }
        speaker_stats.push(SpeakerVitality {
            speaker_id: sp.clone(),
            line_count: lines.len(),
            total_words: all_words.len(),
            unique_words: uniq.len(),
            lexical_diversity_ttr: (ttr * 1000.0).round() / 1000.0,
            mattr_100: (mattr * 1000.0).round() / 1000.0,
            avg_words_per_line: (avg * 10.0).round() / 10.0,
            std_dev_words: (sd * 10.0).round() / 10.0,
        });

        if lines.len() >= 3 {
            let step = (lines.len() / 5).max(1);
            let sample: Vec<String> = lines.iter().step_by(step).take(5).cloned().collect();
            blinded_voice_test.push(BlindedVoiceSample {
                anonymous_slot: format!("Speaker_{}", (b'A' + (idx % 26) as u8) as char),
                true_speaker_id: sp.clone(),
                sample_lines: sample,
            });
        }
    }
    speaker_stats.sort_by(|a, b| b.line_count.cmp(&a.line_count));

    let mut mood_rhythm: Vec<MoodRhythmStats> = mood_lengths
        .into_iter()
        .map(|(mood, lens)| {
            let (avg, sd) = mean_and_stddev(&lens);
            MoodRhythmStats {
                mood,
                line_count: lens.len(),
                avg_words: (avg * 10.0).round() / 10.0,
                std_dev_words: (sd * 10.0).round() / 10.0,
            }
        })
        .collect();
    mood_rhythm.sort_by(|a, b| b.line_count.cmp(&a.line_count));

    if mood_rhythm.len() >= 2 {
        let min_avg = mood_rhythm
            .iter()
            .map(|m| m.avg_words)
            .fold(f64::INFINITY, f64::min);
        let max_avg = mood_rhythm
            .iter()
            .map(|m| m.avg_words)
            .fold(0.0_f64, f64::max);
        if (max_avg - min_avg).abs() < 1.2 && total_translated_lines >= 40 {
            monotony_alerts.push(format!(
                "Flat pacing across scene moods (avg words tightly clustered between {min_avg:.1} and {max_avg:.1})"
            ));
        }
    }

    let mut top_repeated_trigrams: Vec<(String, usize)> = trigram_counts
        .into_iter()
        .filter(|(_, c)| *c >= 4)
        .collect();
    top_repeated_trigrams.sort_by(|a, b| b.1.cmp(&a.1));
    top_repeated_trigrams.truncate(20);

    VitalityReport {
        target_lang: lang,
        total_translated_lines,
        speaker_stats,
        mood_rhythm,
        top_repeated_trigrams,
        monotony_alerts,
        blinded_voice_test,
    }
}

fn compute_mattr(words: &[String], window: usize) -> f64 {
    if words.is_empty() {
        return 0.0;
    }
    let w = window.max(1);
    if words.len() <= w {
        let uniq: BTreeSet<&str> = words.iter().map(String::as_str).collect();
        return uniq.len() as f64 / words.len() as f64;
    }
    let mut freq: BTreeMap<&str, usize> = BTreeMap::new();
    for tok in &words[..w] {
        *freq.entry(tok.as_str()).or_insert(0) += 1;
    }
    let mut sum_unique = freq.len();
    let num_windows = words.len() - w + 1;
    for i in w..words.len() {
        let outgoing = words[i - w].as_str();
        if let Some(c) = freq.get_mut(outgoing) {
            *c -= 1;
            if *c == 0 {
                freq.remove(outgoing);
            }
        }
        let incoming = words[i].as_str();
        *freq.entry(incoming).or_insert(0) += 1;
        sum_unique += freq.len();
    }
    (sum_unique as f64 / num_windows as f64) / (w as f64)
}

fn mean_and_stddev(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
    (mean, var.sqrt())
}
