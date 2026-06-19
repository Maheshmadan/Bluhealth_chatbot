/** Build assistant message objects from backend upload / chat responses. */

export function formatCoverageLine(result) {
  const pages = result.pages ?? result.metadata?.page_count;
  const chunks = result.chunks ?? result.metadata?.chunk_count;
  const parts = [];
  if (pages != null) parts.push(`${pages} page${pages === 1 ? '' : 's'}`);
  if (chunks != null) parts.push(`${chunks} indexed section${chunks === 1 ? '' : 's'}`);
  return parts.length ? parts.join(' · ') : null;
}

export function formatQualityLine(result) {
  const validation = result.validation || {};
  const grounding = result.grounding_validation || {};
  const parts = [];
  if (validation.score != null && validation.score !== '—') {
    parts.push(`Validation ${validation.score}%`);
  }
  if (grounding.accepted_fields != null) {
    parts.push(`${grounding.accepted_fields} fields grounded`);
  }
  if (grounding.rejected_fields != null && grounding.rejected_fields > 0) {
    parts.push(`${grounding.rejected_fields} flagged`);
  }
  return parts.length ? parts.join(' · ') : null;
}

export function buildUploadMessage(result) {
  const base = { timestamp: Date.now() };

  if (result.healthcare_rejected || result.type === 'classification_rejected') {
    return {
      ...base,
      role: 'assistant',
      variant: 'rejected',
      filenames: result.uploaded,
      content: result.content,
      classification: result.classification,
      type: 'classification_rejected',
    };
  }

  if (result.auto_analyzed && result.content) {
    const coverage = formatCoverageLine(result);
    return {
      ...base,
      role: 'assistant',
      variant: 'fileReady',
      filenames: result.uploaded,
      content: result.content,
      docx_file: result.docx_file,
      reports: result.reports,
      type: result.type || 'process',
      validation: result.validation,
      grounding_validation: result.grounding_validation,
      pipelineStats: coverage,
      pages: result.pages,
      chunks: result.chunks,
    };
  }

  if (result.analysis_error) {
    return {
      ...base,
      role: 'assistant',
      variant: 'fileReady',
      filenames: result.uploaded,
      content:
        `Auto-analysis failed: ${result.analysis_error}\n\n` +
        'Please **upload the PDF again** to retry.',
    };
  }

  const coverage = formatCoverageLine(result);
  return {
    ...base,
    role: 'assistant',
    variant: 'fileReady',
    filenames: result.uploaded,
    content:
      (coverage ? `${coverage} extracted.\n\n` : '') +
      (result.message || 'Upload again once OPENAI_API_KEY is configured on the server.'),
    pages: result.pages,
    chunks: result.chunks,
  };
}

export function buildChatMessage(response) {
  const content =
    (response.content && String(response.content).trim()) ||
    'Sorry, I could not generate a reply. Please try again.';
  const base = {
    role: 'assistant',
    content,
    timestamp: Date.now(),
    type: response.type,
    mode: response.mode,
    docx_file: response.docx_file,
    reports: response.reports,
    validation: response.validation,
    grounding_validation: response.grounding_validation,
  };

  if (response.healthcare_rejected || response.type === 'classification_rejected') {
    return {
      ...base,
      variant: 'rejected',
      classification: response.classification,
    };
  }

  if (response.type === 'chat_and_report' || response.docx_file || response.reports?.length) {
    return { ...base, variant: 'fileReady' };
  }

  if (response.type === 'document_chat') {
    return { ...base, variant: 'documentChat' };
  }

  return base;
}
