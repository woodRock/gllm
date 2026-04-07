import { 
  CreateWebWorkerMLCEngine, 
  type MLCEngineInterface,
  type ChatOptions
} from "@mlc-ai/web-llm";

/**
 * For Gemma 4 (released April 2026), WebLLM v0.2.85+ includes prebuilt configurations.
 * By using the official prebuilt ID, WebLLM will automatically locate the correct 
 * model artifacts and WASM libraries from its own registry.
 */
export const MODEL_ID = "Gemma-4-E4B-it-q4f16_1-MLC";

export interface EngineConfig {
  useWebGPU: boolean;
  useTurboQuant: boolean;
}

export class EngineManager {
  private static instance: EngineManager;
  private engine: MLCEngineInterface | null = null;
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
    onProgress: (report: any) => void,
    config?: Partial<EngineConfig>
  ): Promise<MLCEngineInterface> {
    if (this.engine) return this.engine;

    this.config = { ...this.config, ...config };
    
    /**
     * TurboQuant KV cache optimization:
     * This is a specialized flag for high-efficiency inference on Mac/M2/M3.
     */
    const chatOpts: ChatOptions = {
      // @ts-ignore
      kv_cache_config: this.config.useTurboQuant ? {
        kv_cache_dtype: "turboquant",
      } : undefined,
    };

    try {
      console.log(`[EngineManager] Loading PREBUILT model: ${MODEL_ID}`);
      
      const worker = new Worker(
        new URL('../worker.ts', import.meta.url),
        { type: 'module' }
      );

      /**
       * By passing the official MODEL_ID and NOT providing a custom appConfig,
       * WebLLM will use its internal prebuilt model library.
       */
      this.engine = await CreateWebWorkerMLCEngine(
        worker,
        MODEL_ID,
        {
          initProgressCallback: (report) => {
            console.log("[EngineManager] MLC:", report.text);
            onProgress(report);
          },
        },
        chatOpts
      );

      console.log("[EngineManager] Engine initialized using prebuilt config.");
      return this.engine;
    } catch (err: any) {
      console.error("[EngineManager] Initialization Error:", err);
      throw new Error(`Failed to load prebuilt model ${MODEL_ID}. Ensure you are using the latest version of @mlc-ai/web-llm. Error: ${err.message || err}`);
    }
  }

  getEngine(): MLCEngineInterface | null {
    return this.engine;
  }
}
