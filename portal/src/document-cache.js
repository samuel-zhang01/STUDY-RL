// Keep recent readings ready to render. Older ones stay in this tab as small
// blobs so back navigation also works offline. No notes or progress go here.
async function pack(document) {
  const raw = new Blob([JSON.stringify(document)]);
  if (!globalThis.CompressionStream || !globalThis.DecompressionStream) return raw;
  try {
    const stream = raw.stream().pipeThrough(new CompressionStream('gzip'));
    return await new Response(stream, {headers:{'Content-Type':'application/gzip'}}).blob();
  } catch {
    return raw;
  }
}

async function unpack(saved) {
  const blob = await saved;
  const body = blob.type === 'application/gzip'
    ? blob.stream().pipeThrough(new DecompressionStream('gzip'))
    : blob;
  return new Response(body).json();
}

export function createDocumentReader(load) {
  const recent = new Map();
  const archived = new Map();
  const pending = new Map();

  function remember(id, document) {
    recent.delete(id);
    recent.set(id, document);
    if (recent.size > 8) {
      const oldest = recent.keys().next().value;
      archived.set(oldest, pack(recent.get(oldest)));
      recent.delete(oldest);
    }
    return document;
  }

  return function getDocument(id) {
    if (recent.has(id)) return Promise.resolve(remember(id, recent.get(id)));
    if (pending.has(id)) return pending.get(id);
    const saved = archived.get(id);
    archived.delete(id);
    const request = saved ? unpack(saved).catch(() => load(id)) : load(id);
    const result = request.then(doc => remember(id, doc)).finally(() => pending.delete(id));
    pending.set(id, result);
    return result;
  };
}
