import { WebWorkerMLCEngineHandler } from "@mlc-ai/web-llm";

let hfToken: string | null = null;
const originalFetch = self.fetch;

// Monkey-patch fetch to add Authorization header for Hugging Face requests
// @ts-expect-error: Overwriting global fetch in worker for authentication
self.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
  const url = typeof input === 'string' ? input : (input instanceof URL ? input.toString() : input.url);
  
  if (hfToken && url.includes('huggingface.co')) {
    const newInit = { ...init };
    const headers = new Headers(newInit.headers || {});
    headers.set('Authorization', `Bearer ${hfToken}`);
    newInit.headers = headers;
    return originalFetch(input, newInit);
  }
  
  return originalFetch(input, init);
};

const handler = new WebWorkerMLCEngineHandler();

self.onmessage = (msg: MessageEvent) => {
  if (msg.data && msg.data.type === 'SET_TOKEN') {
    hfToken = msg.data.token;
    console.log("[Worker] Hugging Face token set.");
    return;
  }
  handler.onmessage(msg);
};
