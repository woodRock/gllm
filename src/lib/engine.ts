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
export const MODEL_ID = "gemma-4-e2b-it-q4f16_1-MLC";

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
    
    /**
     * TurboQuant KV cache optimization:
     * This is a specialized flag for high-efficiency inference on Mac/M2/M3.
     */
    const chatOpts: ChatOptions = {
      // @ts-ignore: TurboQuant is a newer feature not yet fully typed in the base SDK
      kv_cache_config: this.config.useTurboQuant ? {
        kv_cache_dtype: "turboquant",
      } : undefined,
    };

    try {
      console.log(`[EngineManager] Loading model with custom config: ${MODEL_ID}`);
      
      this.worker = new Worker(
        new URL('../worker.ts', import.meta.url),
        { type: 'module' }
      );

      this.worker.onerror = (e) => {
        console.error("[EngineManager] Worker Error Event:", e);
      };

      if (this.config.hfToken) {
        this.worker.postMessage({ type: 'SET_TOKEN', token: this.config.hfToken });
      }

      /**
       * Gemma 4 support using the community-verified repository.
       */
      const appConfig = {
        model_list: [
          {
            model: "https://huggingface.co/welcoma/gemma-4-E2B-it-q4f16_1-MLC/resolve/main",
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
            console.log("[EngineManager] MLC:", report.text);
            onProgress(report);
          },
        },
        chatOpts
      );

      console.log("[EngineManager] Engine initialized with custom appConfig.");
      return this.engine;
    } catch (err: unknown) {
      console.error("[EngineManager] Raw Initialization Error:", err);
      let errorMessage = "Unknown error";
      if (err instanceof Error) {
        errorMessage = err.message;
      } else if (typeof err === 'object' && err !== null) {
        try {
          errorMessage = JSON.stringify(err);
        } catch {
          errorMessage = String(err);
        }
      } else {
        errorMessage = String(err);
      }
      throw new Error(`Failed to load model ${MODEL_ID}. Ensure you are using a compatible browser. Error: ${errorMessage}`);
    }
  }

  getEngine(): MLCEngineInterface | null {
    return this.engine;
  }
}
