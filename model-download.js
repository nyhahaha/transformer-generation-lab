import { cachedResponse, saveResponse, forgetResponse, shardCacheURL } from './model-cache.js';
import { readResourceBytes, requestResource } from './model-request.js';

export const PART_BYTES = 1024 * 1024;

async function sha256(bytes) {
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(hash, value => value.toString(16).padStart(2, '0')).join('');
}

function partURL(base, shard, start, end) {
  const url = shardCacheURL(base, shard);
  url.searchParams.set('part', `${start}-${end - 1}`);
  return url;
}

async function forgetParts(base, shard) {
  for (let start = 0; start < shard.bytes; start += PART_BYTES) {
    await forgetResponse(partURL(base, shard, start, Math.min(start + PART_BYTES, shard.bytes)));
  }
}

export async function downloadShard(shard, base, {
  fetcher = fetch, advance = () => {}, restored = () => {}, onRetry = () => {}, signal, requestOptions = {},
} = {}) {
  const cacheURL = shardCacheURL(base, shard);
  const saved = await cachedResponse(cacheURL);
  if (saved) {
    try {
      const bytes = new Uint8Array(await saved.arrayBuffer());
      if (bytes.length === shard.bytes && await sha256(bytes) === shard.sha256) {
        restored(bytes.length);
        return { bytes, saved: true };
      }
    } catch {
      // A broken cache entry must not prevent a fresh download.
    }
    await forgetResponse(cacheURL);
  }

  const bytes = new Uint8Array(shard.bytes);
  const url = new URL(shard.file, base);
  let accepted = 0;
  for (let start = 0; start < bytes.length; start += PART_BYTES) {
    if (signal?.aborted) throw new DOMException('下载已取消', 'AbortError');
    const end = Math.min(start + PART_BYTES, bytes.length);
    const cachePart = partURL(base, shard, start, end);
    const savedPart = await cachedResponse(cachePart);
    if (savedPart) {
      try {
        const part = new Uint8Array(await savedPart.arrayBuffer());
        if (part.length === end - start && await sha256(part) === savedPart.headers.get('X-Part-SHA256')) {
          bytes.set(part, start);
          accepted += part.length;
          restored(part.length);
          continue;
        }
      } catch {
        // Keep other completed parts when just this cache entry is damaged.
      }
      await forgetResponse(cachePart);
    }

    const result = await requestResource(url, fetcher, async (response, touch) => {
      // Python's local static server may ignore Range and return the whole file.
      if (response.status === 200) {
        await readResourceBytes(response, touch, { expectedBytes: bytes.length, target: bytes });
        return { whole: true };
      }
      if (response.status !== 206 || response.headers.get('Content-Range') !== `bytes ${start}-${end - 1}/${bytes.length}`) {
        await response.body?.cancel().catch(() => {});
        const error = new Error('服务器返回的权重分段与请求不符');
        error.retryable = false;
        throw error;
      }
      await readResourceBytes(response, touch, { expectedBytes: end - start, target: bytes.subarray(start, end) });
      return { whole: false };
    }, { ...requestOptions, headers: { Range: `bytes=${start}-${end - 1}` }, signal, onRetry });

    if (result.whole) {
      advance(bytes.length - accepted);
      break;
    }
    const part = bytes.subarray(start, end);
    await saveResponse(cachePart, new Response(part, { headers: {
      'Content-Type': 'application/octet-stream', 'Content-Length': String(part.length), 'X-Part-SHA256': await sha256(part),
    } }));
    accepted += part.length;
    // Count only completed parts, so a failed attempt never inflates progress.
    advance(part.length);
  }

  if (await sha256(bytes) !== shard.sha256) {
    await forgetParts(base, shard);
    throw new Error(`权重校验失败（${shard.file}），已清理该文件的分段缓存，请重新加载`);
  }
  const persisted = await saveResponse(cacheURL, new Response(bytes, { headers: {
    'Content-Type': 'application/octet-stream', 'Content-Length': String(bytes.length),
  } }));
  // Do not keep a second copy of a fully persisted file. If storage is full,
  // leave completed parts available for the next attempt instead.
  if (persisted) await forgetParts(base, shard);
  return { bytes, saved: persisted };
}
