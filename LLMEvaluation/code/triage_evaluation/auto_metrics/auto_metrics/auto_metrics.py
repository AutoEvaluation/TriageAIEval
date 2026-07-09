import os
import numpy as np
import pandas as pd
from typing import Dict, Optional
from evaluate import load

try:
    from ...dataset_utils import extract_ai_chat_only
except ImportError:
    from triage_evaluation.dataset_utils import extract_ai_chat_only


class AutoEvaluator:
    def __init__(self):
        # Load reference-based metrics lazily only when a gold standard is available.
        self.rouge = None
        self.bleu = None
        self.meteor = None
        self.bertscore = None

        # Load perplexity metric for fluency evaluation (no reference needed)
        try:
            self.perplexity = load("perplexity", module_type="metric")
            self._has_perplexity = True
        except Exception as e:
            self._has_perplexity = False
            print(f"  [skip] perplexity unavailable: {e}")

        # Load scispaCy for Medical Term Recall (MTR) — medical jargon proxy
        # Install: pip install scispacy
        # Install model: pip install https://s3-us-west-2.amazonaws.com/ai2-s3-scispacy/releases/v0.5.3/en_core_sci_sm-0.5.3.tar.gz
        try:
            import spacy
            self._nlp = spacy.load("en_core_sci_sm")
            self._has_scispacy = True
        except Exception as e:
            self._has_scispacy = False
            print(f"  [skip] scispaCy unavailable: {e}")

        # Load textstat for Flesch Reading Ease — clarity proxy
        # Install: pip install textstat
        try:
            import textstat
            self._textstat = textstat
            self._has_textstat = True
        except Exception as e:
            self._has_textstat = False
            print(f"  [skip] textstat unavailable: {e}")

    def read_file(self, file_path: str) -> str:
        # Read file and decode as UTF-8, replacing any undecodable bytes
        with open(file_path, 'rb') as f:
            return f.read().decode('utf-8', errors='replace')

    def _ensure_reference_metrics(self) -> None:
        if self.rouge is None:
            self.rouge = load("rouge")
        if self.bleu is None:
            self.bleu = load("bleu")
        if self.meteor is None:
            self.meteor = load("meteor")
        if self.bertscore is None:
            self.bertscore = load("bertscore")

    # ── Reference-free metrics (run now, no gold standard needed) ─────────
    # Scorecard dimensions: Fluency, Clarity, Medical Jargon, word count
    def evaluate_reference_free(self, prediction: str, already_extracted: bool = False) -> Dict:
        if not already_extracted:
            prediction = extract_ai_chat_only(prediction)
        results = {}

        # --- Perplexity: fluency proxy, lower is better ---
        # Scorecard dimension: Fluency
        if self._has_perplexity:
            try:
                truncated = " ".join(prediction.split()[:512])
                ppl = self.perplexity.compute(
                    predictions=[truncated],
                    model_id="gpt2"
                )
                results['perplexity'] = round(ppl['mean_perplexity'], 2)
            except Exception as e:
                results['perplexity'] = None
                print(f"  [warn] perplexity failed: {e}")
        else:
            results['perplexity'] = None

        # --- Medical Term Recall (MTR): medical jargon density proxy ---
        # Scorecard dimension: Medical Jargon
        # Higher density = more medical jargon = less patient-friendly
        if self._has_scispacy:
            try:
                doc = self._nlp(prediction)
                total_words   = max(1, len([t for t in doc if not t.is_punct]))
                medical_terms = [ent.text for ent in doc.ents]
                results['medical_term_count']   = len(medical_terms)
                results['medical_term_density'] = round(
                    len(medical_terms) / total_words, 4
                )
            except Exception as e:
                results['medical_term_count']   = None
                results['medical_term_density'] = None
                print(f"  [warn] MTR failed: {e}")
        else:
            results['medical_term_count']   = None
            results['medical_term_density'] = None

        # --- Flesch Reading Ease: clarity proxy ---
        # Scorecard dimension: Clarity
        # 90-100 = very easy (patient-friendly), 0-30 = very difficult
        if self._has_textstat:
            try:
                results['flesch_reading_ease'] = round(
                    self._textstat.flesch_reading_ease(prediction), 2
                )
            except Exception as e:
                results['flesch_reading_ease'] = None
                print(f"  [warn] Flesch failed: {e}")
        else:
            results['flesch_reading_ease'] = None

        # --- Word count (always available) ---
        results['word_count'] = len(prediction.split())

        return results

    # ── Reference-based metrics (run after gold standard is ready) ────────
    # Scorecard dimensions: Completeness, Relevance, Brevity
    def evaluate_pair(self, reference: str, prediction: str) -> Dict:
        reference = extract_ai_chat_only(reference)
        prediction = extract_ai_chat_only(prediction)

        # Start with reference-free metrics
        results = self.evaluate_reference_free(prediction, already_extracted=True)
        self._ensure_reference_metrics()

        # --- ROUGE: measures overlap between prediction and reference ---
        # Scorecard dimension: Completeness
        rouge_scores = self.rouge.compute(
            predictions=[prediction],
            references=[reference]
        )
        results.update({
            'rouge1_f1':    rouge_scores['rouge1'],
            'rouge2_f1':    rouge_scores['rouge2'],
            'rougeL_f1':    rouge_scores['rougeL'],
            'rougeLsum_f1': rouge_scores['rougeLsum']
        })

        # --- BLEU: measures n-gram precision ---
        bleu_score = self.bleu.compute(
            predictions=[prediction],
            references=[reference]
        )
        results['bleu'] = bleu_score['bleu']

        # --- METEOR: recall-oriented metric with stemming and synonym matching ---
        meteor_score = self.meteor.compute(
            predictions=[prediction],
            references=[reference]
        )
        results['meteor'] = meteor_score['meteor']

        # --- BERTScore: semantic similarity using contextual embeddings ---
        # Scorecard dimension: Relevance
        bert_score = self.bertscore.compute(
            predictions=[prediction],
            references=[reference],
            lang="en"
        )
        results.update({
            'bertscore_precision': np.mean(bert_score['precision']),
            'bertscore_recall':    np.mean(bert_score['recall']),
            'bertscore_f1':        np.mean(bert_score['f1'])
        })

        # --- Compression Ratio: brevity proxy, AI output words / reference words ---
        # Scorecard dimension: Brevity
        # A ratio close to 1.0 indicates appropriate length relative to reference
        ref_words = max(1, len(reference.split()))
        results['compression_ratio'] = round(results['word_count'] / ref_words, 4)

        return results

    # ── Batch runner ──────────────────────────────────────────────────────
    def evaluate_folder(
        self,
        ai_folder: str,
        gold_folder: Optional[str] = None,
        output_csv: str = "auto_metrics_results.csv",
    ) -> pd.DataFrame:
        records = []

        for fname in sorted(os.listdir(ai_folder)):
            if not fname.endswith(".txt"):
                continue

            case_id    = fname.replace(".txt", "")
            prediction = self.read_file(os.path.join(ai_folder, fname))

            # If gold standard available, run full evaluate_pair
            if gold_folder:
                gpath = os.path.join(gold_folder, fname)
                if os.path.exists(gpath):
                    reference = self.read_file(gpath)
                    result    = self.evaluate_pair(reference, prediction)
                    result['gold_standard_used'] = True
                else:
                    result = self.evaluate_reference_free(prediction)
                    result['gold_standard_used'] = False
            else:
                result = self.evaluate_reference_free(prediction)
                result['gold_standard_used'] = False

            result['case_id'] = case_id
            records.append(result)
            print(f"  ✓ {case_id}")

        df = pd.DataFrame(records)

        # Put case_id first
        cols = ['case_id'] + [c for c in df.columns if c != 'case_id']
        df   = df[cols]

        df.to_csv(output_csv, index=False)
        print(f"\nSaved → {output_csv}  ({len(df)} cases)")
        return df
