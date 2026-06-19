/** User-facing pipeline step labels (main topic only — no filenames or subdetails). */
export const STEP_DISPLAY_LABELS = {
  connect: 'Connecting',
  upload: 'Upload',
  extraction: 'Reading document',
  metadata: 'Document analysis',
  classification: 'Healthcare classification',
  ocr: 'Text recognition',
  chunking: 'Document indexing',
  chunk_summarization: 'Clinical extraction',
  review_consolidation: 'Review & consolidation',
  structured_extraction: 'Structured extraction',
  final_synthesis: 'Generating report',
  entity_extraction: 'Extracting facts',
  normalization: 'Normalizing data',
  validation: 'Quality validation',
  report_generation: 'Building report',
  complete: 'Complete',
  error: 'Processing failed',
};

/** @deprecated Use getStepDisplayLabel — kept for any legacy imports */
export const PIPELINE_STEP_LABELS = Object.fromEntries(
  Object.entries(STEP_DISPLAY_LABELS).map(([id, label]) => [
    id,
    { agent: label, task: label },
  ]),
);

export function getStepDisplayLabel(event) {
  const stepId = event?.step_id;
  if (stepId && STEP_DISPLAY_LABELS[stepId]) {
    return STEP_DISPLAY_LABELS[stepId];
  }
  if (stepId) {
    return stepId
      .split('_')
      .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
      .join(' ');
  }
  return 'Processing';
}

/** Normalize SSE progress events for display — strips backend detail/filename noise. */
export function enrichProgressEvent(event) {
  if (!event?.step_id) return event;
  return {
    ...event,
    displayLabel: getStepDisplayLabel(event),
  };
}

/** Steps not shown in the UI. */
export const HIDDEN_PROGRESS_STEPS = new Set(['connect']);

/** The single step to display — active module only, not the full history. */
export function getCurrentProgressEvent(events) {
  const visible = (events || [])
    .map(enrichProgressEvent)
    .filter((ev) => ev.step_id && !HIDDEN_PROGRESS_STEPS.has(ev.step_id));

  if (!visible.length) return null;

  for (let i = visible.length - 1; i >= 0; i -= 1) {
    if (visible[i].status === 'in_progress') return visible[i];
  }
  for (let i = visible.length - 1; i >= 0; i -= 1) {
    if (visible[i].status === 'failed') return visible[i];
  }

  return visible[visible.length - 1];
}

/** Keys used to upsert one timeline row per pipeline step. */
export function progressEventKey(event) {
  return event?.step_id || 'processing';
}
