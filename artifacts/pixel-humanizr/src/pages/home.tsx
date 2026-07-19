import { useEffect, useState, useRef } from "react";
import { 
  useSubmitHumanize, 
  useGetJob, 
  useSaveGalleryItem,
  getGetJobQueryKey,
  HumanizeSettingsIntensity
} from "@workspace/api-client-react";
import { Layout } from "@/components/Layout";
import { TerminalLog } from "@/components/TerminalLog";
import { BeforeAfterSlider } from "@/components/BeforeAfterSlider";
import { useFileUpload } from "@/hooks/use-file-upload";
import { useLocation } from "wouter";

export default function Home() {
  const [, setLocation] = useLocation();
  const fileUpload = useFileUpload();
  const submitHumanize = useSubmitHumanize();
  const saveGalleryItem = useSaveGalleryItem();

  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  
  // Settings
  const [intensity, setIntensity] = useState<HumanizeSettingsIntensity>('medium');
  const [edgeJitter, setEdgeJitter] = useState(true);
  const [ditherVariation, setDitherVariation] = useState(true);
  const [errorInjection, setErrorInjection] = useState(false);
  const [frequencyClean, setFrequencyClean] = useState(true);
  const [symmetryBreaker, setSymmetryBreaker] = useState(false);
  const [textureOverlay, setTextureOverlay] = useState(true);

  const { data: job, error: jobError } = useGetJob(activeJobId!, {
    query: {
      enabled: !!activeJobId,
      queryKey: getGetJobQueryKey(activeJobId!),
      refetchInterval: (query) => {
        const status = query.state.data?.status;
        return status === 'pending' || status === 'processing' ? 1000 : false;
      }
    }
  });

  const handleStart = () => {
    if (!fileUpload.base64Image) return;

    submitHumanize.mutate({
      data: {
        imageData: fileUpload.base64Image,
        filename: fileUpload.filename || "upload.png",
        settings: {
          intensity,
          edgeJitter,
          ditherVariation,
          errorInjection,
          frequencyClean,
          symmetryBreaker,
          textureOverlay
        }
      }
    }, {
      onSuccess: (res) => {
        setActiveJobId(res.jobId);
      }
    });
  };

  const handleSaveToGallery = () => {
    if (!job?.resultImageData || !fileUpload.base64Image) return;

    saveGalleryItem.mutate({
      data: {
        filename: fileUpload.filename || "humanized.png",
        resultImageData: job.resultImageData,
        originalImageData: fileUpload.base64Image,
        settings: {
          intensity,
          edgeJitter,
          ditherVariation,
          errorInjection,
          frequencyClean,
          symmetryBreaker,
          textureOverlay
        }
      }
    }, {
      onSuccess: () => {
        setLocation("/gallery");
      }
    });
  };

  const isProcessing = job?.status === 'pending' || job?.status === 'processing';
  const isDone = job?.status === 'done';
  const isError = job?.status === 'error';

  const downloadResult = () => {
    if (!job?.resultImageData) return;
    const link = document.createElement('a');
    link.href = `data:image/png;base64,${job.resultImageData}`;
    link.download = `humanized_${fileUpload.filename || "image"}.png`;
    link.click();
  };

  return (
    <Layout>
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        
        {/* Left Column - Controls */}
        <div className="space-y-6">
          <div className="border border-border bg-card p-4">
            <h2 className="text-xl font-bold mb-4 border-b border-border pb-2 uppercase tracking-widest">
              [ 1. Input Data ]
            </h2>
            
            {!fileUpload.base64Image ? (
              <div 
                className={`border-2 border-dashed p-8 text-center cursor-pointer transition-colors ${
                  fileUpload.isDragging ? "border-primary bg-primary/10" : "border-border hover:border-primary/50"
                }`}
                onDragOver={fileUpload.onDragOver}
                onDragLeave={fileUpload.onDragLeave}
                onDrop={fileUpload.onDrop}
                onClick={() => document.getElementById('file-upload')?.click()}
              >
                <input 
                  id="file-upload" 
                  type="file" 
                  accept="image/png, image/jpeg, image/gif" 
                  className="hidden" 
                  onChange={fileUpload.onFileInput} 
                />
                <div className="text-4xl mb-4 font-serif">▣</div>
                <p className="text-sm font-bold uppercase mb-2">Initialize Data Stream</p>
                <p className="text-xs text-muted-foreground">DRAG & DROP OR CLICK TO BROWSE</p>
                {fileUpload.error && (
                  <p className="text-destructive text-xs mt-4 font-bold">{fileUpload.error}</p>
                )}
              </div>
            ) : (
              <div className="space-y-4">
                <div className="aspect-square bg-black border border-border flex items-center justify-center overflow-hidden p-2 relative group">
                  <img 
                    src={`data:image/png;base64,${fileUpload.base64Image}`} 
                    alt="Original" 
                    className="max-w-full max-h-full object-contain"
                    style={{ imageRendering: 'pixelated' }}
                  />
                  <button 
                    onClick={fileUpload.reset}
                    className="absolute inset-0 bg-black/80 text-destructive font-bold opacity-0 group-hover:opacity-100 flex items-center justify-center transition-opacity"
                    disabled={isProcessing}
                  >
                    [ ABORT / CLEAR ]
                  </button>
                </div>
                <div className="text-xs text-muted-foreground truncate">
                  FILE: {fileUpload.filename}
                </div>
              </div>
            )}
          </div>

          <div className={`border border-border bg-card p-4 transition-opacity ${!fileUpload.base64Image ? 'opacity-50 pointer-events-none' : ''}`}>
            <h2 className="text-xl font-bold mb-4 border-b border-border pb-2 uppercase tracking-widest">
              [ 2. Parameters ]
            </h2>
            
            <div className="space-y-4">
              <div>
                <label className="text-xs font-bold block mb-2">INTENSITY_LEVEL</label>
                <select 
                  value={intensity}
                  onChange={(e) => setIntensity(e.target.value as HumanizeSettingsIntensity)}
                  className="w-full bg-black border border-border text-primary p-2 text-xs uppercase focus:outline-none focus:border-primary"
                  disabled={isProcessing}
                >
                  <option value="gentle">01 - GENTLE</option>
                  <option value="medium">02 - MEDIUM</option>
                  <option value="strong">03 - STRONG</option>
                  <option value="extreme">04 - EXTREME</option>
                </select>
              </div>

              <div className="space-y-2 border-t border-border pt-4">
                <label className="text-xs font-bold block mb-2">PROCESSING_FLAGS</label>
                
                {[
                  { id: 'edgeJitter', label: 'EDGE_JITTER', value: edgeJitter, setter: setEdgeJitter },
                  { id: 'ditherVariation', label: 'DITHER_VAR', value: ditherVariation, setter: setDitherVariation },
                  { id: 'errorInjection', label: 'ERR_INJECT', value: errorInjection, setter: setErrorInjection },
                  { id: 'frequencyClean', label: 'FREQ_CLEAN', value: frequencyClean, setter: setFrequencyClean },
                  { id: 'symmetryBreaker', label: 'SYM_BREAK', value: symmetryBreaker, setter: setSymmetryBreaker },
                  { id: 'textureOverlay', label: 'TEX_OVERLAY', value: textureOverlay, setter: setTextureOverlay },
                ].map(flag => (
                  <label key={flag.id} className="flex items-center gap-3 cursor-pointer group">
                    <div className={`w-4 h-4 border flex items-center justify-center ${flag.value ? 'bg-primary border-primary text-black' : 'border-border group-hover:border-primary/50'}`}>
                      {flag.value && <span className="text-[10px] font-bold">✓</span>}
                    </div>
                    <input 
                      type="checkbox" 
                      className="hidden" 
                      checked={flag.value}
                      onChange={(e) => flag.setter(e.target.checked)}
                      disabled={isProcessing}
                    />
                    <span className={`text-xs ${flag.value ? 'text-primary font-bold' : 'text-muted-foreground'}`}>
                      {flag.label}
                    </span>
                  </label>
                ))}
              </div>
            </div>

            <button
              onClick={handleStart}
              disabled={!fileUpload.base64Image || isProcessing}
              className={`w-full mt-6 py-3 px-4 font-bold tracking-widest uppercase transition-all ${
                !fileUpload.base64Image || isProcessing 
                  ? 'bg-muted text-muted-foreground cursor-not-allowed border border-border'
                  : 'bg-primary text-primary-foreground hover:bg-transparent hover:text-primary border border-primary hover:shadow-[0_0_15px_rgba(57,255,20,0.5)]'
              }`}
            >
              {isProcessing ? '[ PROCESSING... ]' : '[ EXECUTE_HUMANIZE ]'}
            </button>
          </div>
        </div>

        {/* Right Column - Output & Terminal */}
        <div className="lg:col-span-2 space-y-6 flex flex-col h-full">
          <div className="flex-1 border border-border bg-card p-4 min-h-[400px] flex flex-col">
            <h2 className="text-xl font-bold mb-4 border-b border-border pb-2 uppercase tracking-widest flex justify-between items-center">
              <span>[ 3. Visual Output ]</span>
              {job?.progressPercent != null && isProcessing && (
                <span className="text-sm font-normal">
                  COMPLETION: {job.progressPercent}%
                </span>
              )}
            </h2>
            
            <div className="flex-1 bg-black border border-border relative overflow-hidden flex items-center justify-center">
              {!activeJobId && !fileUpload.base64Image && (
                <div className="text-muted-foreground text-sm flex flex-col items-center gap-2">
                  <div className="animate-pulse">AWAITING_INPUT</div>
                </div>
              )}

              {!activeJobId && fileUpload.base64Image && (
                <div className="text-muted-foreground text-sm">
                  READY_TO_PROCESS
                </div>
              )}

              {isProcessing && (
                <div className="w-full max-w-md p-8">
                  <div className="h-4 w-full border border-primary bg-black overflow-hidden relative">
                    <div 
                      className="absolute top-0 left-0 bottom-0 bg-primary transition-all duration-300 ease-out flex items-center justify-end pr-2 text-[10px] text-black font-bold"
                      style={{ width: `${job?.progressPercent || 0}%` }}
                    >
                      {job?.progressPercent || 0}%
                    </div>
                  </div>
                  <div className="text-center mt-4 text-xs animate-pulse text-primary">
                    EXECUTING HEURISTIC PIPELINE...
                  </div>
                </div>
              )}

              {isDone && job?.resultImageData && fileUpload.base64Image && (
                <BeforeAfterSlider 
                  beforeImage={`data:image/png;base64,${fileUpload.base64Image}`}
                  afterImage={`data:image/png;base64,${job.resultImageData}`}
                />
              )}

              {isError && (
                <div className="text-destructive font-bold text-center p-8 border border-destructive bg-destructive/10">
                  <p className="text-xl mb-2">FATAL_ERROR</p>
                  <p className="text-sm">{job?.errorMessage || jobError?.message || 'UNKNOWN EXCEPTION IN PIPELINE'}</p>
                </div>
              )}
            </div>

            {/* Actions for finished job */}
            {isDone && (
              <div className="mt-4 flex gap-4">
                <button
                  onClick={downloadResult}
                  className="flex-1 border border-primary text-primary py-2 text-sm font-bold uppercase hover:bg-primary hover:text-black transition-colors"
                >
                  [ EXPORT_FILE ]
                </button>
                <button
                  onClick={handleSaveToGallery}
                  disabled={saveGalleryItem.isPending}
                  className="flex-1 bg-primary text-black py-2 text-sm font-bold uppercase hover:bg-primary/80 transition-colors disabled:opacity-50"
                >
                  {saveGalleryItem.isPending ? 'SAVING...' : '[ SAVE_TO_ARCHIVE ]'}
                </button>
              </div>
            )}
          </div>

          <div className="border border-border bg-card p-4">
            <h2 className="text-xl font-bold mb-4 border-b border-border pb-2 uppercase tracking-widest text-xs">
              [ SYSTEM_LOG ]
            </h2>
            <TerminalLog logs={job?.processingLog || []} />
          </div>
        </div>
      </div>
    </Layout>
  );
}
