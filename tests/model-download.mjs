import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { beforeEach, test } from 'node:test';
import { downloadShard, PART_BYTES } from '../model-download.js';
import { modelJSON, shardCacheURL } from '../model-cache.js';
import { readResourceBytes, requestResource } from '../model-request.js';
import { loadQwen2 } from '../qwen2-runtime.js';

const base = new URL('https://example.test/qwen2.5/q8-v1/');
const fast = { attempts: 2, retryDelayMs: 0, inactivityMs: 2000 };
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
let entries;

beforeEach(() => {
  entries = new Map();
  globalThis.caches = { open: async () => ({
    match: async url => entries.get(String(url))?.clone(),
    put: async (url, response) => { entries.set(String(url), response.clone()); },
    delete: async url => entries.delete(String(url)),
  }) };
});

function fixture(length = PART_BYTES * 2 + 19) {
  const bytes = Uint8Array.from({ length }, (_, i) => (i * 31) % 251);
  return { bytes, shard: { file: 'block-00.bin', bytes: bytes.length, sha256: digest(bytes), tensors: {} } };
}

function rangeResponse(bytes, range) {
  const [, a, b] = /^bytes=(\d+)-(\d+)$/.exec(range);
  const start = Number(a);
  const end = Number(b) + 1;
  return new Response(bytes.slice(start, end), {
    status: 206, headers: { 'Content-Range': `bytes ${start}-${end - 1}/${bytes.length}` },
  });
}

test('retries a response that fails halfway through, without counting failed bytes', async () => {
  const { bytes, shard } = fixture();
  const calls = [];
  const notices = [];
  let accepted = 0;
  const fetcher = async (_, options) => {
    calls.push(options.headers.Range);
    if (calls.length === 1) {
      let first = true;
      return new Response(new ReadableStream({ pull(controller) {
        if (first) { first = false; controller.enqueue(bytes.slice(0, 100)); }
        else controller.error(new TypeError('network error'));
      } }), { status: 206, headers: { 'Content-Range': `bytes 0-${PART_BYTES - 1}/${bytes.length}` } });
    }
    return rangeResponse(bytes, options.headers.Range);
  };
  const result = await downloadShard(shard, base, {
    fetcher, advance: size => { accepted += size; }, onRetry: notice => notices.push(notice), requestOptions: fast,
  });
  assert.deepEqual(result.bytes, bytes);
  assert.equal(accepted, bytes.length);
  assert.equal(calls[0], calls[1]);
  assert.equal(notices.length, 1);
  assert.equal(notices[0].file, shard.file);
  assert.equal(notices[0].attempt, 2);
});

test('a new load resumes completed parts after retry exhaustion', async () => {
  const { bytes, shard } = fixture();
  await assert.rejects(downloadShard(shard, base, {
    requestOptions: fast,
    fetcher: async (_, options) => {
      if (options.headers.Range.startsWith(`bytes=${PART_BYTES}-`)) throw new TypeError('network error');
      return rangeResponse(bytes, options.headers.Range);
    },
  }), error => error.message.includes(shard.file) && error.message.includes(`bytes=${PART_BYTES}-`) && error.message.includes('已尝试 2 次'));
  assert.equal(entries.size, 1);
  const ranges = [];
  let restored = 0;
  const result = await downloadShard(shard, base, {
    fetcher: async (_, options) => { ranges.push(options.headers.Range); return rangeResponse(bytes, options.headers.Range); },
    restored: size => { restored += size; }, requestOptions: fast,
  });
  assert.deepEqual(result.bytes, bytes);
  assert.equal(restored, PART_BYTES);
  assert.equal(ranges.length, 2);
  assert.ok(ranges.every(range => !range.startsWith('bytes=0-')));
  assert.equal(entries.size, 1, 'completed parts are removed after the full file is saved');
  assert.ok(entries.has(String(shardCacheURL(base, shard))));
});

test('uses existing whole-file caches without downloading again', async () => {
  const { bytes, shard } = fixture(53);
  entries.set(String(shardCacheURL(base, shard)), new Response(bytes));
  let restored = 0;
  const result = await downloadShard(shard, base, {
    restored: size => { restored += size; }, fetcher: () => assert.fail('unexpected download'),
  });
  assert.deepEqual(result.bytes, bytes);
  assert.equal(restored, bytes.length);
});

test('repairs a damaged whole-file cache', async () => {
  const { bytes, shard } = fixture(53);
  entries.set(String(shardCacheURL(base, shard)), new Response(new Uint8Array(53)));
  let requests = 0;
  const result = await downloadShard(shard, base, { fetcher: async (_, options) => {
    requests++;
    return rangeResponse(bytes, options.headers.Range);
  } });
  assert.deepEqual(result.bytes, bytes);
  assert.equal(requests, 1);
});

test('repairs a corrupted cached part before resuming', async () => {
  const { bytes, shard } = fixture(PART_BYTES + 7);
  await assert.rejects(downloadShard(shard, base, { requestOptions: fast, fetcher: async (_, options) => {
    if (!options.headers.Range.startsWith('bytes=0-')) throw new Error('offline');
    return rangeResponse(bytes, options.headers.Range);
  } }));
  const [key, saved] = [...entries][0];
  entries.set(key, new Response(new Uint8Array(PART_BYTES), { headers: saved.headers }));
  const ranges = [];
  const result = await downloadShard(shard, base, { fetcher: async (_, options) => {
    ranges.push(options.headers.Range);
    return rangeResponse(bytes, options.headers.Range);
  } });
  assert.deepEqual(result.bytes, bytes);
  assert.ok(ranges[0].startsWith('bytes=0-'));
});

test('supports a server that ignores Range, including after a cached part', async () => {
  const { bytes, shard } = fixture(PART_BYTES + 7);
  await assert.rejects(downloadShard(shard, base, { requestOptions: fast, fetcher: async (_, options) => {
    if (!options.headers.Range.startsWith('bytes=0-')) throw new Error('offline');
    return rangeResponse(bytes, options.headers.Range);
  } }));
  let accepted = 0;
  const result = await downloadShard(shard, base, {
    restored: size => { accepted += size; }, advance: size => { accepted += size; },
    fetcher: async () => new Response(bytes),
  });
  assert.deepEqual(result.bytes, bytes);
  assert.equal(accepted, bytes.length);
});

test('rejects wrong Content-Range without saving or retrying incorrect data', async () => {
  const { bytes, shard } = fixture(53);
  let requests = 0;
  await assert.rejects(downloadShard(shard, base, { requestOptions: fast, fetcher: async () => {
    requests++;
    return new Response(bytes, { status: 206, headers: { 'Content-Range': 'bytes 1-53/54' } });
  } }), /服务器返回的权重分段与请求不符/);
  assert.equal(requests, 1);
  assert.equal(entries.size, 0);
});

test('retries truncated and oversized responses', async () => {
  const { bytes, shard } = fixture(53);
  for (const length of [12, 54]) {
    entries.clear();
    let requests = 0;
    const result = await downloadShard(shard, base, { requestOptions: fast, fetcher: async (_, options) => {
      if (++requests === 1) return new Response(new Uint8Array(length), {
        status: 206, headers: { 'Content-Range': 'bytes 0-52/53' },
      });
      return rangeResponse(bytes, options.headers.Range);
    } });
    assert.deepEqual(result.bytes, bytes);
    assert.equal(requests, 2);
  }
});

test('keeps in-memory loading usable when persistent storage is unavailable', async () => {
  globalThis.caches = { open: async () => { throw new Error('QuotaExceededError'); } };
  const { bytes, shard } = fixture(53);
  const result = await downloadShard(shard, base, { fetcher: async (_, options) => rangeResponse(bytes, options.headers.Range) });
  assert.deepEqual(result.bytes, bytes);
  assert.equal(result.saved, false);
});

test('deletes invalid parts when final SHA-256 does not match the manifest', async () => {
  const { bytes, shard } = fixture(53);
  await assert.rejects(downloadShard(shard, base, {
    fetcher: async (_, options) => rangeResponse(new Uint8Array(53), options.headers.Range),
  }), /权重校验失败/);
  assert.equal(entries.size, 0);
  const result = await downloadShard(shard, base, { fetcher: async (_, options) => rangeResponse(bytes, options.headers.Range) });
  assert.deepEqual(result.bytes, bytes);
});

test('retries configuration/tokenizer downloads too', async () => {
  let requests = 0;
  const url = new URL('weights.json', base);
  const data = await modelJSON(url, async () => {
    requests++;
    return requests === 1 ? new Response('unavailable', { status: 503 }) : Response.json({ ready: true });
  }, fast);
  assert.deepEqual(data, { ready: true });
  assert.equal(requests, 2);
  assert.deepEqual(await modelJSON(url, () => assert.fail('unexpected download')), data);
});

test('404 is reported with the resource name and is not retried', async () => {
  let requests = 0;
  await assert.rejects(modelJSON(new URL('missing.json', base), async () => {
    requests++;
    return new Response('missing', { status: 404 });
  }, fast), error => /missing.json/.test(error.message) && /HTTP 404/.test(error.message));
  assert.equal(requests, 1);
});

test('retries a stalled request and aborts the old connection', async () => {
  let requests = 0;
  let aborted = 0;
  const data = await requestResource(new URL('stall.bin', base), async (_, { signal }) => {
    if (++requests === 1) return new Promise((resolve, reject) => signal.addEventListener('abort', () => {
      aborted++;
      reject(new DOMException('aborted', 'AbortError'));
    }, { once: true }));
    return new Response(new Uint8Array([1, 2]));
  }, (response, touch) => readResourceBytes(response, touch, { expectedBytes: 2 }), { ...fast, inactivityMs: 20 });
  assert.deepEqual(data, new Uint8Array([1, 2]));
  assert.equal(aborted, 1);
  assert.equal(requests, 2);
});

test('a slow but active stream is not stopped by a total-duration timeout', async () => {
  let requests = 0;
  const data = await requestResource(new URL('slow.bin', base), async () => {
    requests++;
    let count = 0;
    return new Response(new ReadableStream({ async pull(controller) {
      await pause(60);
      if (++count <= 5) controller.enqueue(new Uint8Array([count]));
      else controller.close();
    } }));
  }, (response, touch) => readResourceBytes(response, touch), { ...fast, inactivityMs: 200 });
  assert.deepEqual(data, new Uint8Array([1, 2, 3, 4, 5]));
  assert.equal(requests, 1);
});

test('an interrupted body that stops producing data also times out and retries', async () => {
  let requests = 0;
  let aborted = 0;
  const result = await requestResource(new URL('body-stall.bin', base), async (_, { signal }) => {
    if (++requests !== 1) return new Response(new Uint8Array([4, 5]));
    return new Response(new ReadableStream({ start(controller) {
      controller.enqueue(new Uint8Array([4]));
      signal.addEventListener('abort', () => {
        aborted++;
        controller.error(new DOMException('aborted', 'AbortError'));
      }, { once: true });
    } }));
  }, (response, touch) => readResourceBytes(response, touch, { expectedBytes: 2 }), { ...fast, inactivityMs: 20 });
  assert.deepEqual(result, new Uint8Array([4, 5]));
  assert.equal(requests, 2);
  assert.equal(aborted, 1);
});

test('cancels an in-flight download without retrying after its parent fails', async () => {
  const controller = new AbortController();
  let requests = 0;
  const pending = requestResource(new URL('cancel.bin', base), async (_, { signal }) => {
    requests++;
    return new Promise((resolve, reject) => signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')), { once: true }));
  }, response => response.arrayBuffer(), { ...fast, signal: controller.signal });
  controller.abort();
  await assert.rejects(pending, { name: 'AbortError' });
  assert.equal(requests, 1);
});

test('model loading never exceeds two simultaneous weight requests', async () => {
  const { bytes, shard } = fixture(8);
  const manifest = { format: 'qwen2-row-int8-v1', width: 896, depth: 24, heads: 14, vocab: 151936,
    totalBytes: bytes.length * 25, shards: Array.from({ length: 25 }, (_, i) => ({ ...shard, file: `block-${i}.bin` })) };
  let active = 0;
  let peak = 0;
  const events = [];
  await loadQwen2(event => events.push(event), async (url, options) => {
    if (url.pathname.endsWith('weights.json')) return Response.json(manifest);
    active++;
    peak = Math.max(peak, active);
    return new Response(new ReadableStream({ async start(controller) {
      await pause(2);
      controller.enqueue(bytes);
      controller.close();
      active--;
    } }), { status: 206, headers: { 'Content-Range': `bytes 0-${bytes.length - 1}/${bytes.length}` } });
  });
  assert.equal(peak, 2);
  assert.equal(events.at(-1).phase, 'ready');
  assert.equal(events.at(-1).downloaded, manifest.totalBytes);
  assert.ok(events.filter(event => event.loaded !== undefined).every(event => event.loaded <= manifest.totalBytes));
});
