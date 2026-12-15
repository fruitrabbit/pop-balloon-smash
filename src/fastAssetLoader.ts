const AI_CACHE_NAME = 'pop-balloon-ai-cache-v2';

export interface AssetProgress {
  loaded: number;
  total: number;
  fromCache: boolean;
}

export interface FetchRaceOptions {
  cacheKey: string;
  urls: string[];
  expectedBytes: number;
  minValidBytes?: number;
  onProgress?: (p: AssetProgress) => void;
}

/**
 * Fetches a binary AI asset (ONNX / TFLite / WASM / JS) as fast as possible:
 *  1. Instant hit from persistent Cache API (<20ms, zero network on repeat visits!)
 *  2. Races up to 3 diverse CDN mirrors in parallel, reporting live byte-level progress
 *     from the leading stream and aborting lagging mirrors early so the fastest CDN gets
 *     100% of available bandwidth!
 *  3. Strict inactivity watchdogs prevent hanging forever on stalled mobile/overseas links.
 */
export async function fetchCachedAssetWithRace(opts: FetchRaceOptions): Promise<{
  bytes: Uint8Array;
  fromCache: boolean;
}> {
  const { cacheKey, urls, expectedBytes, minValidBytes = 10_000, onProgress } = opts;

  // 1. Check persistent Cache API first
  let cache: Cache | null = null;
  try {
    if (typeof caches !== 'undefined') {
      cache = await caches.open(AI_CACHE_NAME);
      const cached = await cache.match(cacheKey);
      if (cached && cached.ok) {
        const buf = new Uint8Array(await cached.arrayBuffer());
        if (buf.byteLength >= minValidBytes) {
          onProgress?.({ loaded: buf.byteLength, total: buf.byteLength, fromCache: true });
          return { bytes: buf, fromCache: true };
        }
      }
    }
  } catch {
    cache = null;
  }

  // Deduplicate URLs preserving order
  const uniqueUrls = Array.from(new Set(urls.filter(Boolean)));
  if (uniqueUrls.length === 0) {
    throw new Error(`No URLs configured for ${cacheKey}`);
  }

  // On localhost / LAN dev servers, don't waste bandwidth racing external CDNs — fetch local first
  const isLocalHost =
    window.location.hostname === 'localhost' ||
    window.location.hostname === '127.0.0.1' ||
    window.location.hostname.startsWith('192.168.') ||
    window.location.hostname.startsWith('10.');

  const primaryGroup = isLocalHost ? uniqueUrls.slice(0, 1) : uniqueUrls.slice(0, 3);
  const backupGroup = isLocalHost ? uniqueUrls.slice(1) : uniqueUrls.slice(3);

  let bytes: Uint8Array | null = null;
  let lastErr: unknown = null;

  try {
    bytes = await raceUrls(primaryGroup, expectedBytes, minValidBytes, (loaded, total) => {
      onProgress?.({ loaded, total, fromCache: false });
    });
  } catch (err) {
    lastErr = err;
  }

  // Sequential fallback for any remaining backup mirrors
  if (!bytes && backupGroup.length > 0) {
    for (const url of backupGroup) {
      try {
        bytes = await raceUrls([url], expectedBytes, minValidBytes, (loaded, total) => {
          onProgress?.({ loaded, total, fromCache: false });
        });
        break;
      } catch (err) {
        lastErr = err;
      }
    }
  }

  if (!bytes) {
    throw lastErr ?? new Error(`Failed to download ${cacheKey}`);
  }

  // Persist into Cache API for instant future opens
  if (cache) {
    try {
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      await cache.put(
        cacheKey,
        new Response(copy.buffer, {
          headers: { 'Content-Type': 'application/octet-stream' },
        })
      );
    } catch {
      // Ignore storage quota errors in private browsing
    }
  }

  onProgress?.({ loaded: bytes.byteLength, total: bytes.byteLength, fromCache: false });
  return { bytes, fromCache: false };
}

async function raceUrls(
  urls: string[],
  expectedBytes: number,
  minValidBytes: number,
  onProgress: (loaded: number, total: number) => void
): Promise<Uint8Array> {
  return new Promise<Uint8Array>((resolve, reject) => {
    const controllers = urls.map(() => (typeof AbortController !== 'undefined' ? new AbortController() : null));
    const loadedByIdx = new Array<number>(urls.length).fill(0);
    const totalByIdx = new Array<number>(urls.length).fill(expectedBytes);
    const alive = new Array<boolean>(urls.length).fill(true);
    const startedAt = performance.now();

    let settled = false;
    let remaining = urls.length;
    let lastReportedLoaded = -1;
    let lastErr: unknown = null;

    const abortAllExcept = (keepIdx: number) => {
      for (let i = 0; i < controllers.length; i++) {
        if (i !== keepIdx && alive[i]) {
          alive[i] = false;
          controllers[i]?.abort();
        }
      }
    };

    const reportLeadProgress = () => {
      if (settled) return;
      let bestIdx = 0;
      let bestLoaded = -1;
      for (let i = 0; i < urls.length; i++) {
        if (loadedByIdx[i] > bestLoaded) {
          bestLoaded = loadedByIdx[i];
          bestIdx = i;
        }
      }
      if (bestLoaded > lastReportedLoaded) {
        lastReportedLoaded = bestLoaded;
        onProgress(bestLoaded, Math.max(totalByIdx[bestIdx], bestLoaded));
      }

      // Smart early-cut: once one mirror clearly pulls ahead after 900ms, cancel lagging mirrors
      // so the winning CDN gets 100% of the network pipe!
      if (urls.length > 1 && performance.now() - startedAt > 900 && bestLoaded >= 200_000) {
        let secondLoaded = 0;
        for (let i = 0; i < urls.length; i++) {
          if (i !== bestIdx && alive[i] && loadedByIdx[i] > secondLoaded) {
            secondLoaded = loadedByIdx[i];
          }
        }
        if (bestLoaded > secondLoaded * 1.65 + 150_000) {
          abortAllExcept(bestIdx);
        }
      }
    };

    urls.forEach((url, idx) => {
      const controller = controllers[idx];
      const isSameOrigin = url.startsWith(window.location.origin);
      // Connect timeout 7s (12s if single URL), inactivity timeout 9s once streaming starts
      const connectTimeoutMs = urls.length > 1 ? 7500 : 15000;
      let timer = window.setTimeout(() => controller?.abort(), connectTimeoutMs);

      const bumpWatchdog = () => {
        window.clearTimeout(timer);
        timer = window.setTimeout(() => controller?.abort(), 9500);
      };

      (async () => {
        try {
          const resp = await fetch(url, {
            mode: isSameOrigin ? 'same-origin' : 'cors',
            signal: controller?.signal,
          });
          if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
          bumpWatchdog();

          const contentLen = Number(resp.headers.get('content-length') || 0);
          if (contentLen > 0) totalByIdx[idx] = contentLen;

          let bytes: Uint8Array;
          if (resp.body && typeof resp.body.getReader === 'function') {
            const reader = resp.body.getReader();
            const chunks: Uint8Array[] = [];
            let loaded = 0;
            while (true) {
              const { done, value } = await reader.read();
              if (done) break;
              if (settled || !alive[idx]) {
                void reader.cancel().catch(() => {});
                throw new Error('Aborted');
              }
              bumpWatchdog();
              if (value) {
                chunks.push(value);
                loaded += value.byteLength;
                loadedByIdx[idx] = loaded;
                reportLeadProgress();
              }
            }
            bytes = new Uint8Array(loaded);
            let offset = 0;
            for (const c of chunks) {
              bytes.set(c, offset);
              offset += c.byteLength;
            }
          } else {
            bytes = new Uint8Array(await resp.arrayBuffer());
            loadedByIdx[idx] = bytes.byteLength;
            reportLeadProgress();
          }

          window.clearTimeout(timer);
          if (bytes.byteLength < minValidBytes) {
            throw new Error(`Truncated response (${bytes.byteLength}B) from ${url}`);
          }

          if (!settled) {
            settled = true;
            abortAllExcept(idx);
            resolve(bytes);
          }
        } catch (err) {
          window.clearTimeout(timer);
          alive[idx] = false;
          if (!settled) {
            lastErr = err;
            remaining--;
            if (remaining <= 0) {
              settled = true;
              reject(lastErr ?? new Error('All CDN mirrors failed'));
            }
          }
        }
      })();
    });
  });
}

export function formatMB(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
