import { 
  CreateWebWorkerMLCEngine, 
  type MLCEngineInterface,
  type ChatOptions,
  type InitProgressReport
} from "@mlc-ai/web-llm";

/**
 * Gemma 4 (E2B) model optimized for WebLLM.
 * This is the latest generation model from Google DeepMind, 
 * optimized for edge and browser-based inference.
 */
export const MODEL_ID = "gemma-4-E2B-it-q4f16_1-MLC";

export interface EngineConfig {
  useWebGPU: boolean;
  useTurboQuant: boolean;
  hfToken?: string;
}

export class EngineManager {
  private static instance: EngineManager;
  private engine: MLCEngineInterface | null = null;
  private worker: Worker | null = null;
  private config: EngineConfig = {
    useWebGPU: true,
    useTurboQuant: true,
  };

  private constructor() {}

  static getInstance(): EngineManager {
    if (!EngineManager.instance) {
      EngineManager.instance = new EngineManager();
    }
    return EngineManager.instance;
  }

  async isWebGPUSupported(): Promise<boolean> {
    return !!(navigator.gpu);
  }

  async initEngine(
    onProgress: (report: InitProgressReport) => void,
    config?: Partial<EngineConfig>
  ): Promise<MLCEngineInterface> {
    if (this.engine) return this.engine;

    this.config = { ...this.config, ...config };
    
    // Pre-flight check for WebGPU features
    if (!navigator.gpu) {
      throw new Error("WebGPU is not available in this browser. Please use Chrome/Brave and ensure it is enabled.");
    }
    
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      throw new Error("Failed to request WebGPU adapter. Hardware acceleration might be disabled or Brave Shields are too strict.");
    }

    // Check for shader-f16 support which is required by the model config
    if (!adapter.features.has("shader-f16")) {
      throw new Error("WebGPU adapter does not support 'shader-f16'. This model requires f16 support. Try a q4f32_1 quantized model or upgrade your GPU drivers.");
    }
    
    /**
     * TurboQuant KV cache optimization:
     * This is a specialized flag for high-efficiency inference on Mac/M2/M3.
     */
    const chatOpts: ChatOptions = {
      // @ts-ignore: TurboQuant is a newer feature not yet fully typed in the base SDK
      kv_cache_config: this.config.useTurboQuant ? {
        kv_cache_dtype: "turboquant",
      } : undefined,
      // Budgeting for Edge Devices (Brave/Blink)
      // @ts-ignore
      low_batch_size: 1,
      // @ts-ignore
      max_window_size: 2048,
    };

    try {
      console.log(`[EngineManager] Loading model: ${MODEL_ID}`);
      console.log("[EngineManager] Config:", JSON.stringify({ ...this.config, hfToken: this.config.hfToken ? "(set)" : "(not set)" }));
      
      this.worker = new Worker(
        new URL('../worker.ts', import.meta.url),
        { type: 'module' }
      );

      this.worker.onmessage = (e) => {
        if (e.data && e.data.kind === "return" && e.data.content && e.data.content.error) {
          console.error("[EngineManager] Worker returned an error message:", e.data.content.error);
        } else {
          console.debug("[EngineManager] Worker message:", e.data);
        }
      };

      this.worker.onerror = (e) => {
        console.error("[EngineManager] Worker Error Event:", e);
      };

      if (this.config.hfToken) {
        console.log("[EngineManager] Sending HF token to worker");
        this.worker.postMessage({ type: 'SET_TOKEN', token: this.config.hfToken });
      }

      /**
       * Gemma 4 E2B support using the community-verified repository.
       */
      const appConfig = {
        model_list: [
          {
            model: "https://huggingface.co/welcoma/gemma-4-E2B-it-q4f16_1-MLC",
            model_id: MODEL_ID,
            model_lib: "https://huggingface.co/welcoma/gemma-4-E2B-it-q4f16_1-MLC/resolve/main/libs/gemma-4-E2B-it-q4f16_1-MLC-webgpu.wasm",
            required_features: ["shader-f16"],
          },
        ],
      };

      this.engine = await CreateWebWorkerMLCEngine(
        this.worker,
        MODEL_ID,
        {
          appConfig,
          initProgressCallback: (report) => {
            console.log("[EngineManager] MLC Progress:", report.text);
            onProgress(report);
          },
          // Some versions of WebLLM can use the token directly in the config
          // @ts-ignore: Custom extension for gated models
          hfToken: this.config.hfToken,
          // Optimization for smaller memory budgets
          // @ts-ignore
          attention_sink_size: -1,
        },
        chatOpts
      );

      console.log("[EngineManager] Engine initialized successfully.");
      return this.engine;
    } catch (err: unknown) {
      console.log("[EngineManager] Raw Initialization Error:", err);
      console.error("[EngineManager] Initialization Failure Details:", err);
      
      let errorMessage = "Unknown initialization error";
      
      if (typeof err === 'string') {
        errorMessage = err;
      } else if (err instanceof Error) {
        errorMessage = err.message + (err.stack ? "\nStack: " + err.stack : "");
      } else if (typeof err === 'object' && err !== null) {
        try {
          const details: Record<string, any> = {
            _type: Object.prototype.toString.call(err),
            _constructor: err.constructor ? err.constructor.name : "unknown"
          };
          
          let currentObj = err;
          while (currentObj && currentObj !== Object.prototype) {
            Object.getOwnPropertyNames(currentObj).forEach(prop => {
              if (!(prop in details)) {
                try {
                  details[prop] = (err as any)[prop];
                } catch {
                  details[prop] = "[unreadable]";
                }
              }
            });
            currentObj = Object.getPrototypeOf(currentObj);
          }
          
          const json = JSON.stringify(details, null, 2);
          errorMessage = (json === "{}") ? String(err) : json;
        } catch {
          errorMessage = "Could not stringify object error: " + String(err);
        }
      } else {
        errorMessage = String(err);
      }
      
      // Final catch for the infamous [object Object] string
      if (errorMessage === "[object Object]" || errorMessage === "{}" || errorMessage === "{}") {
        errorMessage = `Opaque Error (Type: ${typeof err}). This usually means a non-Error object was thrown and stringified. Check the browser console and look for "[Worker Interceptor]" or "[Worker] Internal Error Object" for the original data.`;
      }
      
      throw new Error(`Failed to load model ${MODEL_ID}. Error: ${errorMessage}`);
    }
  }

  getEngine(): MLCEngineInterface | null {
    return this.engine;
  }
}
