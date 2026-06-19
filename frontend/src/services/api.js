/** Trigger browser download from a Blob and optional filename. */
export function downloadBlob(blob, filename = 'BluHealth_Report.docx') {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

/** Trigger browser download from inline docx payload (chat responses). */
export function downloadDocxFile(docxFile) {
  if (!docxFile?.content_base64) return;
  const binary = atob(docxFile.content_base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  const blob = new Blob([bytes], {
    type:
      docxFile.media_type
      || 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  });
  downloadBlob(blob, docxFile.filename || 'BluHealth_Report.docx');
}

const API_BASE = import.meta.env.VITE_API_URL || '';

async function parseError(res) {
  const err = await res.json().catch(() => ({}));
  const detail = err.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) return detail.map((d) => d.msg || JSON.stringify(d)).join('; ');
  return `Request failed (${res.status})`;
}

function filenameFromDisposition(disposition) {
  if (!disposition) return 'BluHealth_Report.docx';
  const match = disposition.match(/filename\*?=(?:UTF-8''|")?([^";]+)"?/i);
  return match?.[1] ? decodeURIComponent(match[1]) : 'BluHealth_Report.docx';
}

/** Upload one PDF; browser downloads the Word report when processing finishes. */
export async function uploadFile(file) {
  const form = new FormData();
  form.append('file', file);

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), UPLOAD_TIMEOUT_MS);

  try {
    const res = await fetch(`${API_BASE}/api/process`, {
      method: 'POST',
      body: form,
      signal: controller.signal,
    });
    if (!res.ok) {
      throw new Error(await parseError(res));
    }

    const blob = await res.blob();
    const filename = filenameFromDisposition(res.headers.get('Content-Disposition'));
    downloadBlob(blob, filename);
    return { filename, uploaded: [file.name] };
  } catch (err) {
    if (err.name === 'AbortError') {
      throw new Error(
        'Upload processing timed out. Large PDFs may need more time — try again or split the document.',
      );
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
  }
}


const CHAT_TIMEOUT_MS = 180_000;
/** Upload + multi-pass extraction can run several minutes on large PDFs. */
const UPLOAD_TIMEOUT_MS = 600_000;

export async function sendChat(message, mode = 'chat') {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), CHAT_TIMEOUT_MS);
  try {
    const res = await fetch(`${API_BASE}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, mode }),
      signal: controller.signal,
    });
    if (!res.ok) throw new Error(await parseError(res));
    return res.json();
  } catch (err) {
    if (err.name === 'AbortError') {
      throw new Error(
        'The request took too long. Try a shorter question, or upload a PDF for full DOCX analysis.',
      );
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
  }
}

export async function checkHealth() {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error(`Backend health check failed (${res.status})`);
  return res.json();
}
