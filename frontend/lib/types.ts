export type SplitPart = { total: number; normal: number; judol: number };

export type SplitInfo = {
  strategy: string;
  random_state: number;
  train: SplitPart;
  val: SplitPart;
  test: SplitPart;
  leakage_checked: boolean;
  leakage_found: number;
};

export type HistoryRow = {
  epoch: number;
  train_loss: number;
  val_loss: number;
  val_accuracy: number;
  val_precision_1: number;
  val_recall_1: number;
  val_f1_1: number;
  val_f1_macro: number;
  best_checkpoint: boolean;
};

export type TestMetrics = {
  loss: number;
  accuracy: number;
  precision_1: number;
  recall_1: number;
  f1_1: number;
  f1_macro: number;
};

export type ClassificationRow = {
  label: string;
  precision: number | null;
  recall: number | null;
  f1_score: number;
  support: number;
};

export type ThresholdRow = {
  threshold: number;
  precision_1: number;
  recall_1: number;
  f1_1: number;
};

export type PipelineStep = {
  id: number;
  title: string;
  notebook_section: string;
  summary: string;
  detail: string;
};

export type ArtifactFile = {
  path: string;
  exists: boolean;
  size_bytes: number;
  modified: string | null;
};

export type ModelInfo = {
  architecture?: string;
  num_labels?: number;
  hidden_size?: number;
  num_hidden_layers?: number;
  num_attention_heads?: number;
  vocab_size?: number;
  max_position_embeddings?: number;
  total_parameters?: number;
  model_dir?: string;
  model_dir_exists?: boolean;
  baseline_path?: string;
  baseline_exists?: boolean;
  dataset_path?: string;
  dataset_exists?: boolean;
  model_loaded?: boolean;
  tokenizer_loaded?: boolean;
  baseline_loaded?: boolean;
  device?: string;
  torch_version?: string;
  cuda_available?: boolean;
  load_error?: string | null;
};

export type HistogramBucket = { bucket: string; min: number; max: number; count: number };

export type DatasetStats = {
  raw: {
    rows: number;
    columns: string[];
    label_counts: Record<string, number>;
    missing: Record<string, number>;
    duplicate_texts: number;
    sample_rows: { text: string; label: number; text_preprocessed: string | null }[];
  };
  cleaning: {
    rows_loaded: number;
    rows_after_dropna: number;
    conflicting_texts: number;
    rows_after_dedup: number;
    removed_rows: number;
    label_counts_after_dedup: Record<string, number>;
    proportions_after_dedup: Record<string, number>;
    duplicate_ratio: number;
  };
  split: SplitInfo;
  eda: {
    char_length_histogram: HistogramBucket[];
    word_length_histogram: HistogramBucket[];
    char_length_by_class: { normal: HistogramBucket[]; judol: HistogramBucket[] };
    avg_char_length: { all: number; normal: number; judol: number };
    avg_word_length: { all: number; normal: number; judol: number };
    median_char_length: number;
    median_word_length: number;
    top_tokens_normal: { token: string; count: number }[];
    top_tokens_judol: { token: string; count: number }[];
  };
  samples: { id: number; label: number; text: string; text_norm: string }[];
  artifacts: ArtifactFile[];
};

export type OverviewResponse = {
  ok: boolean;
  meta: {
    title: string;
    subtitle: string;
    task: string;
    positive_label: string;
    negative_label: string;
    dataset_path: string;
    source_notebook: string;
    model_dir: string;
    baseline_model: string;
    base_model: string;
  };
  config: Record<string, string | number>;
  model: ModelInfo;
  dataset: {
    raw: DatasetStats["raw"];
    cleaning: DatasetStats["cleaning"];
    split: SplitInfo;
    eda: DatasetStats["eda"];
  };
  class_weights: Record<string, string | number>;
  optimization: Record<string, string | number>;
  history: HistoryRow[];
  training_summary: { best_val_f1_macro: number; best_epoch: number; history: HistoryRow[] };
  test_metrics: TestMetrics;
  confusion_matrix: {
    labels: string[];
    matrix: number[][];
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  };
  classification_report: ClassificationRow[];
  threshold_tuning: {
    metric: string;
    best_threshold: number;
    best_f1: number;
    rows: ThresholdRow[];
  };
  notebook_examples: { text: string; prob_judol: number; prediction: number }[];
  prediction_examples: string[];
  pipeline_steps: PipelineStep[];
  artifacts: ArtifactFile[];
};

export type DatasetResponse = {
  ok: boolean;
  dataset_path: string;
  raw: DatasetStats["raw"];
  cleaning: DatasetStats["cleaning"];
  split: SplitInfo;
  eda: DatasetStats["eda"];
  samples: DatasetStats["samples"];
  artifacts: ArtifactFile[];
  notebook_summary: Record<string, unknown>;
};

export type SampleItem = { id: number; text: string; text_norm: string; label: number };
export type SamplesResponse = {
  ok: boolean;
  total: number;
  offset: number;
  limit: number;
  label: string;
  query: string;
  items: SampleItem[];
};

export type PipelineResponse = {
  ok: boolean;
  meta: OverviewResponse["meta"];
  config: Record<string, string | number>;
  raw_dataset: {
    rows: number;
    columns: string[];
    label_counts: Record<string, number>;
    missing: Record<string, number>;
    duplicate_texts: number;
  };
  cleaning: {
    rows_after_dropna: number;
    conflicting_texts: number;
    rows_after_dedup: number;
    label_counts_after_dedup: Record<string, number>;
    proportions_after_dedup: Record<string, number>;
    removed_rows: number;
    duplicate_ratio: number;
  };
  split: SplitInfo;
  class_weights: Record<string, string | number>;
  tokenization: Record<string, string | number | boolean>;
  model: ModelInfo;
  optimization: Record<string, string | number>;
  history: HistoryRow[];
  training_summary: { best_val_f1_macro: number; best_epoch: number; history: HistoryRow[] };
  test_metrics: TestMetrics;
  confusion_matrix: OverviewResponse["confusion_matrix"];
  classification_report: ClassificationRow[];
  threshold_tuning: OverviewResponse["threshold_tuning"];
  notebook_examples: { text: string; prob_judol: number; prediction: number }[];
  prediction_examples: string[];
  pipeline_steps: PipelineStep[];
  artifacts: ArtifactFile[];
  live: { rows_loaded: number; rows_after_dedup: number; conflicting_texts: number };
};

export type PreprocessStep = {
  key: string;
  title: string;
  description: string;
  result: string;
};

export type PreprocessResponse = {
  ok: boolean;
  original: string;
  steps: PreprocessStep[];
  normalized_text: string;
  baseline_clean_text: string;
  original_length: number;
  normalized_length: number;
  tokenization: {
    normalized_text: string;
    tokens: string[];
    token_count: number;
    truncated: boolean;
    max_length: number;
  } | null;
};

export type BaselineResult = {
  available: boolean;
  model: string;
  label?: number;
  label_name?: string;
  prob_judol?: number;
  prob_normal?: number;
  cleaned_text?: string;
  agrees_with_bert?: boolean;
  error?: string;
};

export type PredictResponse = {
  ok: boolean;
  text: string;
  normalized_text: string;
  tokens: string[];
  token_count: number;
  truncated: boolean;
  max_length: number;
  threshold: number;
  prediction: {
    label: number;
    label_name: string;
    is_judol: boolean;
    prob_judol: number;
    prob_normal: number;
    confidence: number;
  };
  baseline: BaselineResult;
  latency_ms: number;
  model: {
    name: string;
    base_model: string;
    device: string;
    max_length: number;
  };
};
