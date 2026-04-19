import { WebWorkerMLCEngineHandler } from "@mlc-ai/web-llm";

// 1. IMMEDIATE MONKEY-PATCH (Before any other imports or initialization)
const originalPostMessage = self.postMessage.bind(self);
// @ts-ignore
self.postMessage = (message: any, transfer?: any) => {
  if (message && message.kind === "return" && message.content && message.content.error) {
    // Log as error so it stands out in the console
    console.error("[Worker Interceptor] Intercepted Error Message:", message.content.error);
    
    // If it's a stringified object, try to help the main thread by adding context
    if (message.content.error === "[object Object]") {
      message.content.error = "[Worker Interceptor] The worker encountered an error that was stringified to '[object Object]'. Check the Worker's console for 'Internal Error Object' to see the full details.";
    }
  }
  return originalPostMessage(message, transfer);
};

let hfToken: string | null = null;
const originalFetch = self.fetch;

// Monkey-patch fetch to add Authorization header for Hugging Face requests
// @ts-ignore: Overwriting global fetch in worker for authentication
self.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
  const url = typeof input === 'string' ? input : (input instanceof URL ? input.toString() : input.url);
  
  if (hfToken && url.includes('huggingface.co')) {
    const newInit = { ...init };
    const headers = new Headers(newInit.headers || {});
    headers.set('Authorization', `Bearer ${hfToken}`);
    newInit.headers = headers;
    console.debug(`[Worker] Fetching gated resource: ${url}`);
    const response = await originalFetch(input, newInit);
    if (!response.ok) {
      console.error(`[Worker] Fetch Error (${response.status} ${response.statusText}): ${url}`);
    }
    return response;
  }
  
  console.debug(`[Worker] Fetching: ${url}`);
  const response = await originalFetch(input, init);
  if (!response.ok) {
    console.error(`[Worker] Fetch Error (${response.status} ${response.statusText}): ${url}`);
  }
  return response;
};

const handler = new WebWorkerMLCEngineHandler();

self.onunhandledrejection = (event) => {
  const reason = event.reason;
  let error: string;

  if (reason instanceof Error) {
    error = reason.message + (reason.stack ? "\n" + reason.stack : "");
  } else if (typeof reason === 'object' && reason !== null) {
    // Emscripten WASM exceptions surface as objects with a numeric `ptr` field
    const asAny = reason as any;
    if (typeof asAny.ptr === 'number' && typeof (self as any).getExceptionMessage === 'function') {
      try { error = `WASM exception (ptr=${asAny.ptr}): ${(self as any).getExceptionMessage(asAny.ptr)}`; }
      catch { error = `WASM exception ptr=${asAny.ptr}`; }
    } else {
      const ownKeys = Object.getOwnPropertyNames(reason);
      const serialized = ownKeys.length
        ? JSON.stringify(reason, ownKeys, 2)
        : `(no own props) constructor=${reason.constructor?.name} toString=${String(reason)}`;
      error = serialized;
    }
  } else {
    error = String(reason);
  }

  console.error("[Worker] Unhandled Rejection raw:", reason);
  console.error("[Worker] Unhandled Rejection message:", error);
  self.postMessage({ kind: "return", content: { error: `Unhandled Rejection: ${error}` } });
};

self.onmessage = (msg: MessageEvent) => {
  try {
    if (msg.data && msg.data.type === 'SET_TOKEN') {
      hfToken = msg.data.token;
      console.log("[Worker] Hugging Face token set.");
      return;
    }
    handler.onmessage(msg);
  } catch (err: unknown) {
    let error: string;
    if (err instanceof Error) {
      error = err.message + "\n" + err.stack;
    } else if (typeof err === 'object' && err !== null) {
      try {
        // Try standard stringify first
        const simple = JSON.stringify(err);
        if (simple !== "{}") {
          error = simple;
        } else {
          // Fallback to property names for Error-like objects
          error = JSON.stringify(err, Object.getOwnPropertyNames(err), 2);
        }
      } catch {
        error = String(err);
      }
    } else {
      error = String(err);
    }
    
    if (error === "{}" || error === "[]" || error === "[object Object]") {
      error = `Opaque Error (${Object.prototype.toString.call(err)}): ${String(err)}`;
    }

    console.error("[Worker] Internal Error Object:", err);
    console.error("[Worker] Internal Error Message:", error);
    self.postMessage({
      kind: "return",
      uuid: msg.data.uuid,
      content: { error: error }
    });
  }
};

self.onerror = (event) => {
  console.error("[Worker] Global Error:", event);
};
