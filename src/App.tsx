import { useState, useEffect, useRef } from 'react';
import { 
  Send, 
  Settings, 
  Trash2, 
  Cpu, 
  Zap, 
  Loader2,
  Bot,
  User,
  AlertCircle
} from 'lucide-react';
import { EngineManager, type EngineConfig } from './lib/engine';
import { cn } from './lib/utils';

interface Message {
  role: 'user' | 'assistant' | 'system';
  content: string;
}

function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [progress, setProgress] = useState<string>('');
  const [isInitializing, setIsInitializing] = useState(false);
  const [engineReady, setEngineReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [stats, setStats] = useState<string>('');
  
  const [config, setConfig] = useState<EngineConfig>({
    useWebGPU: true,
    useTurboQuant: true,
  });
  const [showSettings, setShowSettings] = useState(false);
  
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const engineManager = EngineManager.getInstance();

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  const handleInitialize = async () => {
    setIsInitializing(true);
    setError(null);
    try {
      const isSupported = await engineManager.isWebGPUSupported();
      if (config.useWebGPU && !isSupported) {
        throw new Error("WebGPU is not supported by your browser. Please use a WebGPU-enabled browser like Chrome 113+ or Edge.");
      }

      await engineManager.initEngine((report) => {
        setProgress(report.text);
      }, config);
      
      setEngineReady(true);
    } catch (err: unknown) {
      console.error("Initialization error details:", err);
      const errorMessage = err instanceof Error ? err.message : String(err);
      setError(errorMessage || "Failed to initialize model.");
    } finally {
      setIsInitializing(false);
    }
  };

  const handleSend = async () => {
    if (!input.trim() || isLoading || !engineReady) return;

    const userMessage: Message = { role: 'user', content: input };
    setMessages(prev => [...prev, userMessage]);
    setInput('');
    setIsLoading(true);

    try {
      const engine = engineManager.getEngine();
      if (!engine) throw new Error("Engine not ready");

      const assistantMessage: Message = { role: 'assistant', content: '' };
      setMessages(prev => [...prev, assistantMessage]);

      const completion = await engine.chat.completions.create({
        messages: [...messages, userMessage].map(m => ({ 
          role: m.role, 
          content: m.content 
        })),
        stream: true,
      });

      let fullContent = '';
      for await (const chunk of completion) {
        const delta = chunk.choices[0]?.delta?.content || "";
        fullContent += delta;
        setMessages(prev => {
          const newMessages = [...prev];
          newMessages[newMessages.length - 1].content = fullContent;
          return newMessages;
        });
      }

      // @ts-expect-error: runtimeStatsText is available on MLCEngine but might not be in the interface
      const runtimeStats = await engine.runtimeStatsText();
      setStats(runtimeStats);

    } catch (err: unknown) {
      const errorMessage = err instanceof Error ? err.message : String(err);
      setError(errorMessage || "Error generating response.");
    } finally {
      setIsLoading(false);
    }
  };

  const clearChat = () => {
    setMessages([]);
    setStats('');
  };

  return (
    <div className="flex h-screen bg-slate-900 text-slate-100 font-sans">
      {/* Sidebar/Settings */}
      {showSettings && (
        <div className="w-80 border-r border-slate-800 p-6 flex flex-col gap-6 bg-slate-950">
          <div className="flex items-center justify-between">
            <h2 className="text-xl font-bold flex items-center gap-2">
              <Settings className="w-5 h-5" /> Settings
            </h2>
            <button onClick={() => setShowSettings(false)} className="hover:text-white">✕</button>
          </div>

          <div className="space-y-6">
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Cpu className="w-4 h-4 text-blue-400" />
                  <span>WebGPU (M2/Mac)</span>
                </div>
                <input 
                  type="checkbox" 
                  checked={config.useWebGPU} 
                  disabled={engineReady || isInitializing}
                  onChange={(e) => setConfig({ ...config, useWebGPU: e.target.checked })}
                  className="w-4 h-4 accent-blue-500"
                />
              </div>
              <p className="text-xs text-slate-500">
                Hardware acceleration for Apple Silicon and modern GPUs.
              </p>
            </div>

            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Zap className="w-4 h-4 text-yellow-400" />
                  <span>TurboQuant Optimization</span>
                </div>
                <input 
                  type="checkbox" 
                  checked={config.useTurboQuant} 
                  disabled={engineReady || isInitializing || !config.useWebGPU}
                  onChange={(e) => setConfig({ ...config, useTurboQuant: e.target.checked })}
                  className="w-4 h-4 accent-yellow-500"
                />
              </div>
              <p className="text-xs text-slate-500">
                Efficient KV cache compression for longer contexts and faster inference.
              </p>
            </div>

            <div className="space-y-4">
              <div className="flex flex-col gap-2">
                <div className="flex items-center gap-2">
                  <Bot className="w-4 h-4 text-purple-400" />
                  <span>Hugging Face Token (Gated)</span>
                </div>
                <input 
                  type="password" 
                  value={config.hfToken || ''} 
                  placeholder="hf_..."
                  disabled={engineReady || isInitializing}
                  onChange={(e) => setConfig({ ...config, hfToken: e.target.value })}
                  className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-1 focus:ring-blue-500"
                />
              </div>
              <p className="text-xs text-slate-500">
                Required for gated models like Gemma 4. Create one at hf.co/settings/tokens.
              </p>
            </div>

            {!engineReady && !isInitializing && (
              <button
                onClick={handleInitialize}
                className="w-full py-2 bg-blue-600 hover:bg-blue-500 rounded-lg font-semibold transition-colors flex items-center justify-center gap-2"
              >
                Load Gemma 4 (E2B)
              </button>
            )}
            
            {engineReady && (
              <div className="p-4 bg-green-900/20 border border-green-800 rounded-lg text-green-400 text-sm">
                Model Loaded and Ready
              </div>
            )}

            <button
              onClick={async () => {
                const confirmed = window.confirm("This will delete the local model files (~4GB). Are you sure?");
                if (confirmed) {
                  const keys = await window.caches.keys();
                  for (const key of keys) {
                    if (key.includes("webllm")) {
                      await window.caches.delete(key);
                    }
                  }
                  window.location.reload();
                }
              }}
              className="w-full py-2 bg-slate-800 hover:bg-slate-700 rounded-lg font-medium transition-colors border border-slate-700 text-slate-300 text-sm"
            >
              Clear Model Cache
            </button>
          </div>
          
          <div className="mt-auto pt-6 border-t border-slate-800">
            <button 
              onClick={clearChat}
              className="flex items-center gap-2 text-slate-400 hover:text-red-400 text-sm transition-colors"
            >
              <Trash2 className="w-4 h-4" /> Clear Chat History
            </button>
          </div>
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 flex flex-col relative overflow-hidden">
        {/* Header */}
        <header className="h-16 border-b border-slate-800 flex items-center justify-between px-6 bg-slate-900/50 backdrop-blur-md">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 bg-blue-600 rounded-lg flex items-center justify-center shadow-lg shadow-blue-500/20">
              <Bot className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="font-bold text-lg leading-none">Local Gemma 4</h1>
              <p className="text-xs text-slate-400 mt-1">E2B-it • TurboQuant Optimized</p>
            </div>
          </div>
          
          <div className="flex items-center gap-4">
            {stats && <span className="text-xs font-mono text-slate-500">{stats}</span>}
            <button 
              onClick={() => setShowSettings(!showSettings)}
              className={cn(
                "p-2 rounded-lg hover:bg-slate-800 transition-colors",
                showSettings && "bg-slate-800 text-blue-400"
              )}
            >
              <Settings className="w-5 h-5" />
            </button>
          </div>
        </header>

        {/* Chat Area */}
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {messages.length === 0 && !isInitializing && !engineReady && (
            <div className="h-full flex flex-col items-center justify-center text-center space-y-6 max-w-md mx-auto">
              <Bot className="w-16 h-16 text-slate-700" />
              <div className="space-y-2">
                <h3 className="text-2xl font-bold">Welcome to Local Gemma 4</h3>
                <p className="text-slate-400">
                  Run high-performance, private AI directly in your browser using WebGPU and TurboQuant.
                </p>
              </div>
              <button
                onClick={handleInitialize}
                className="px-8 py-3 bg-blue-600 hover:bg-blue-500 rounded-xl font-bold transition-all transform hover:scale-105 shadow-xl shadow-blue-500/20"
              >
                Initialize Model
              </button>
            </div>
          )}

          {isInitializing && (
            <div className="h-full flex flex-col items-center justify-center space-y-4">
              <Loader2 className="w-10 h-10 text-blue-500 animate-spin" />
              <div className="text-center space-y-1">
                <p className="font-medium">Loading Model...</p>
                <p className="text-sm text-slate-500 font-mono">{progress}</p>
              </div>
            </div>
          )}

          {messages.map((m, i) => (
            <div 
              key={i} 
              className={cn(
                "flex gap-4 max-w-3xl mx-auto animate-in fade-in slide-in-from-bottom-2",
                m.role === 'user' ? "flex-row-reverse" : "flex-row"
              )}
            >
              <div className={cn(
                "w-8 h-8 rounded-lg flex items-center justify-center shrink-0",
                m.role === 'user' ? "bg-slate-700" : "bg-blue-600"
              )}>
                {m.role === 'user' ? <User className="w-5 h-5" /> : <Bot className="w-5 h-5" />}
              </div>
              <div className={cn(
                "px-4 py-3 rounded-2xl text-sm leading-relaxed",
                m.role === 'user' 
                  ? "bg-slate-800 text-slate-100 rounded-tr-none" 
                  : "bg-slate-800/50 border border-slate-700/50 rounded-tl-none"
              )}>
                {m.content || (isLoading && i === messages.length - 1 ? "Thinking..." : "")}
              </div>
            </div>
          ))}
          <div ref={messagesEndRef} />
        </div>

        {/* Error Alert */}
        {error && (
          <div className="mx-6 mb-4 p-4 bg-red-900/20 border border-red-800/50 rounded-xl flex items-start gap-3 text-red-200 animate-in bounce-in">
            <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" />
            <div className="flex-1 flex justify-between items-center">
              <p className="text-sm">{error}</p>
              <button onClick={() => setError(null)} className="text-red-400 hover:text-red-300">✕</button>
            </div>
          </div>
        )}

        {/* Input Area */}
        <div className="p-6 pt-0">
          <div className="max-w-3xl mx-auto relative group">
            <textarea
              rows={1}
              autoFocus
              placeholder={engineReady ? "Ask Gemma 4 anything..." : "Initialize the model to start chatting"}
              value={input}
              disabled={!engineReady || isLoading}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSend();
                }
              }}
              className="w-full bg-slate-800 border border-slate-700 rounded-2xl py-4 pl-4 pr-14 focus:outline-none focus:ring-2 focus:ring-blue-500/50 focus:border-blue-500/50 resize-none transition-all placeholder:text-slate-500 disabled:opacity-50 shadow-inner"
            />
            <button
              onClick={handleSend}
              disabled={!engineReady || isLoading || !input.trim()}
              className="absolute right-2 top-2 w-10 h-10 bg-blue-600 hover:bg-blue-500 disabled:bg-slate-700 rounded-xl flex items-center justify-center transition-all disabled:opacity-50"
            >
              {isLoading ? <Loader2 className="w-5 h-5 animate-spin" /> : <Send className="w-5 h-5" />}
            </button>
          </div>
          <p className="text-center text-[10px] text-slate-600 mt-4 uppercase tracking-widest">
            Gemma 4 E2B-it • Local Browser Inference • WebGPU & TurboQuant
          </p>
        </div>
      </div>
    </div>
  );
}

export default App;
