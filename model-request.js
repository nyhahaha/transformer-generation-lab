// A timeout measures time without incoming data, not total download duration.
// Slow connections can keep downloading as long as they continue making progress.
export async function readResourceBytes(response, touch, { expectedBytes, target } = {}) {
  const bytes = target ?? (expectedBytes === undefined ? undefined : new Uint8Array(expectedBytes));
  const chunks = [];
  let offset = 0;
  if (response.body) {
    const reader = response.body.getReader();
    try {
      while (true) {
        const { value, done } = await reader.read();
        touch();
        if (done) break;
        if (bytes && offset + value.length > bytes.length) throw new Error('资源长度超出预期');
        if (bytes) bytes.set(value, offset);
        else chunks.push(value);
        offset += value.length;
      }
    } catch (error) {
      await reader.cancel().catch(() => {});
      throw error;
    } finally {
      reader.releaseLock();
    }
  } else {
    const value = new Uint8Array(await response.arrayBuffer());
    touch();
    if (bytes && value.length > bytes.length) throw new Error('资源长度超出预期');
    if (bytes) bytes.set(value);
    else chunks.push(value);
    offset = value.length;
  }
  if (expectedBytes !== undefined && offset !== expectedBytes) throw new Error('资源下载不完整');
  if (bytes) return bytes;
  const combined = new Uint8Array(offset);
  let start = 0;
  for (const chunk of chunks) {
    combined.set(chunk, start);
    start += chunk.length;
  }
  return combined;
}

function abortError() {
  return new DOMException('下载已取消', 'AbortError');
}

function delay(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) { reject(abortError()); return; }
    const cancel = () => { clearTimeout(timer); reject(abortError()); };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', cancel);
      resolve();
    }, ms);
    signal?.addEventListener('abort', cancel, { once: true });
  });
}

export async function requestResource(url, fetcher, consume, {
  headers, signal, onRetry = () => {}, attempts = 4, inactivityMs = 60000, retryDelayMs = 1000,
} = {}) {
  const file = url.pathname.split('/').at(-1);
  const range = headers?.Range;
  const resource = `${file}${range ? `，${range}` : ''}`;
  for (let attempt = 1; attempt <= attempts; attempt++) {
    if (signal?.aborted) throw abortError();
    const controller = new AbortController();
    let timer;
    let rejectPending;
    const pending = new Promise((_, reject) => { rejectPending = reject; });
    const cancel = () => {
      controller.abort();
      rejectPending(abortError());
    };
    const touch = () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        rejectPending(new Error(`连续 ${Math.round(inactivityMs / 1000)} 秒未收到数据`));
        controller.abort();
      }, inactivityMs);
    };
    signal?.addEventListener('abort', cancel, { once: true });
    let failure;
    try {
      touch();
      return await Promise.race([pending, (async () => {
        const response = await fetcher(url, { cache: 'no-store', headers, signal: controller.signal });
        touch();
        if (!response.ok) {
          const error = new Error(`HTTP ${response.status}`);
          error.retryable = response.status === 408 || response.status === 429 || response.status >= 500;
          await response.body?.cancel().catch(() => {});
          throw error;
        }
        return await consume(response, touch);
      })()]);
    } catch (error) {
      if (signal?.aborted) throw abortError();
      failure = error;
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener('abort', cancel);
      controller.abort();
    }
    if (failure.retryable === false || attempt === attempts) {
      throw new Error(`下载失败（${resource}，已尝试 ${attempt} 次）：${failure.message}。可重新加载，已缓存的分段会复用`);
    }
    const waitMs = retryDelayMs * 2 ** (attempt - 1);
    onRetry({ file, range, attempt: attempt + 1, attempts, delayMs: waitMs, reason: failure.message });
    await delay(waitMs, signal);
  }
}
