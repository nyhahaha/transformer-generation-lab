import { readResourceBytes, requestResource } from './model-request.js';

const CACHE_NAME = 'transformer-qwen2-model-v1';

export async function openModelCache() {
  try {
    return await globalThis.caches?.open(CACHE_NAME);
  } catch {
    return undefined;
  }
}

export async function cachedResponse(url) {
  try {
    return await (await openModelCache())?.match(url);
  } catch {
    return undefined;
  }
}

export async function saveResponse(url, response) {
  try {
    const cache = await openModelCache();
    if (!cache) return false;
    await cache.put(url, response);
    return true;
  } catch {
    return false;
  }
}

export async function forgetResponse(url) {
  try {
    await (await openModelCache())?.delete(url);
  } catch {
    // Storage access may be disabled while an in-memory model is still usable.
  }
}

export async function modelJSON(url, fetcher = fetch, options = {}) {
  const saved = await cachedResponse(url);
  if (saved) {
    try {
      return await saved.json();
    } catch {
      await forgetResponse(url);
    }
  }
  return requestResource(url, fetcher, async (response, touch) => {
    const bytes = await readResourceBytes(response, touch);
    const data = JSON.parse(new TextDecoder().decode(bytes));
    await saveResponse(url, new Response(bytes, { headers: { 'Content-Type': 'application/json' } }));
    return data;
  }, options);
}

export function shardCacheURL(base, shard) {
  const url = new URL(shard.file, base);
  url.searchParams.set('sha256', shard.sha256);
  return url;
}

export async function hasCachedQwen2() {
  const base = new URL('./qwen2.5/q8-v1/', import.meta.url);
  const response = await cachedResponse(new URL('weights.json', base));
  if (!response) return false;
  try {
    const manifest = await response.json();
    if (manifest.format !== 'qwen2-row-int8-v1' || manifest.shards?.length !== 25) return false;
    const shards = await Promise.all(manifest.shards.map(shard => cachedResponse(shardCacheURL(base, shard))));
    return shards.every((saved, i) => saved?.headers.get('content-length') === String(manifest.shards[i].bytes));
  } catch {
    return false;
  }
}
