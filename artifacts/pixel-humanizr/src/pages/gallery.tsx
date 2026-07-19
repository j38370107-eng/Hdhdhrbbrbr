import { useState } from "react";
import { 
  useListGallery, 
  useDeleteGalleryItem,
  getListGalleryQueryKey,
  GalleryItem
} from "@workspace/api-client-react";
import { Layout } from "@/components/Layout";
import { useQueryClient } from "@tanstack/react-query";
import { BeforeAfterSlider } from "@/components/BeforeAfterSlider";

export default function Gallery() {
  const queryClient = useQueryClient();
  const { data: items, isLoading } = useListGallery({
    query: { queryKey: getListGalleryQueryKey() }
  });
  const deleteItem = useDeleteGalleryItem();

  const [selectedItem, setSelectedItem] = useState<GalleryItem | null>(null);

  const handleDelete = (id: number) => {
    if (confirm("CONFIRM DELETION OF ARCHIVE ENTRY?")) {
      deleteItem.mutate({ id }, {
        onSuccess: () => {
          queryClient.invalidateQueries({ queryKey: getListGalleryQueryKey() });
          if (selectedItem?.id === id) {
            setSelectedItem(null);
          }
        }
      });
    }
  };

  return (
    <Layout>
      <div className="space-y-6">
        <div className="flex justify-between items-end border-b border-border pb-4">
          <div>
            <h1 className="text-3xl font-bold text-primary uppercase tracking-widest">
              DATA_ARCHIVE
            </h1>
            <p className="text-muted-foreground text-sm mt-1">
              {items?.length || 0} RECORDS FOUND IN STORAGE
            </p>
          </div>
        </div>

        {isLoading ? (
          <div className="flex items-center justify-center py-20 text-primary">
            <div className="animate-pulse flex items-center gap-2">
              <div className="w-4 h-4 bg-primary" />
              <span>ACCESSING STORAGE_MATRIX...</span>
            </div>
          </div>
        ) : !items || items.length === 0 ? (
          <div className="border border-dashed border-border py-20 text-center text-muted-foreground">
            <p className="font-mono uppercase text-sm">NO_RECORDS_FOUND</p>
          </div>
        ) : (
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
            {items.map((item, i) => (
              <div 
                key={item.id} 
                className="group relative border border-border bg-card overflow-hidden cursor-pointer hover:border-primary transition-colors animate-in fade-in zoom-in"
                style={{ animationDelay: `${i * 50}ms`, animationFillMode: 'both' }}
                onClick={() => setSelectedItem(item)}
              >
                <div className="aspect-square bg-black p-2 flex items-center justify-center">
                  <img 
                    src={`data:image/png;base64,${item.resultImageData}`}
                    alt={item.filename}
                    className="max-w-full max-h-full object-contain"
                    style={{ imageRendering: 'pixelated' }}
                  />
                </div>
                
                <div className="p-2 border-t border-border bg-sidebar/90">
                  <p className="text-xs truncate font-bold text-primary">{item.filename}</p>
                  <p className="text-[10px] text-muted-foreground mt-1">
                    {new Date(item.createdAt).toLocaleDateString()}
                  </p>
                </div>

                {/* Overlay actions */}
                <div className="absolute top-2 right-2 opacity-0 group-hover:opacity-100 transition-opacity flex gap-2">
                  <button 
                    onClick={(e) => {
                      e.stopPropagation();
                      handleDelete(item.id);
                    }}
                    className="w-6 h-6 bg-destructive text-black flex items-center justify-center hover:bg-destructive/80 font-bold"
                    title="DELETE"
                  >
                    ×
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Modal for detailed view */}
      {selectedItem && (
        <div className="fixed inset-0 z-50 bg-black/90 flex items-center justify-center p-4 md:p-8 backdrop-blur-sm">
          <div className="bg-card border border-primary w-full max-w-5xl flex flex-col max-h-full shadow-[0_0_30px_rgba(57,255,20,0.15)] animate-in fade-in zoom-in duration-200">
            <div className="border-b border-border p-4 flex justify-between items-center bg-sidebar">
              <div>
                <h3 className="text-primary font-bold">{selectedItem.filename}</h3>
                <p className="text-xs text-muted-foreground">ID: {selectedItem.id.toString().padStart(8, '0')} | RECORDED: {new Date(selectedItem.createdAt).toLocaleString()}</p>
              </div>
              <button 
                onClick={() => setSelectedItem(null)}
                className="w-8 h-8 flex items-center justify-center border border-border hover:bg-primary hover:text-black hover:border-primary transition-colors text-xl leading-none"
              >
                ×
              </button>
            </div>
            
            <div className="p-4 md:p-8 flex-1 overflow-y-auto">
              {selectedItem.originalImageData ? (
                <div className="mb-8">
                  <BeforeAfterSlider 
                    beforeImage={`data:image/png;base64,${selectedItem.originalImageData}`}
                    afterImage={`data:image/png;base64,${selectedItem.resultImageData}`}
                  />
                </div>
              ) : (
                <div className="aspect-video bg-black flex items-center justify-center mb-8 border border-border">
                  <img 
                    src={`data:image/png;base64,${selectedItem.resultImageData}`}
                    alt={selectedItem.filename}
                    className="max-w-full max-h-full object-contain"
                    style={{ imageRendering: 'pixelated' }}
                  />
                </div>
              )}

              {selectedItem.settings && (
                <div className="border border-border p-4 bg-black/50">
                  <h4 className="text-xs font-bold text-muted-foreground mb-3 uppercase border-b border-border pb-2">
                    Execution Parameters
                  </h4>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                    <div className="text-xs">
                      <span className="text-muted-foreground block">INTENSITY</span>
                      <span className="text-primary font-bold uppercase">{selectedItem.settings.intensity || 'default'}</span>
                    </div>
                    <div className="text-xs">
                      <span className="text-muted-foreground block">EDGE_JITTER</span>
                      <span className="text-primary font-bold uppercase">{selectedItem.settings.edgeJitter ? 'TRUE' : 'FALSE'}</span>
                    </div>
                    <div className="text-xs">
                      <span className="text-muted-foreground block">DITHER_VAR</span>
                      <span className="text-primary font-bold uppercase">{selectedItem.settings.ditherVariation ? 'TRUE' : 'FALSE'}</span>
                    </div>
                    <div className="text-xs">
                      <span className="text-muted-foreground block">ERR_INJECT</span>
                      <span className="text-primary font-bold uppercase">{selectedItem.settings.errorInjection ? 'TRUE' : 'FALSE'}</span>
                    </div>
                    <div className="text-xs">
                      <span className="text-muted-foreground block">FREQ_CLEAN</span>
                      <span className="text-primary font-bold uppercase">{selectedItem.settings.frequencyClean ? 'TRUE' : 'FALSE'}</span>
                    </div>
                    <div className="text-xs">
                      <span className="text-muted-foreground block">SYM_BREAK</span>
                      <span className="text-primary font-bold uppercase">{selectedItem.settings.symmetryBreaker ? 'TRUE' : 'FALSE'}</span>
                    </div>
                    <div className="text-xs">
                      <span className="text-muted-foreground block">TEX_OVERLAY</span>
                      <span className="text-primary font-bold uppercase">{selectedItem.settings.textureOverlay ? 'TRUE' : 'FALSE'}</span>
                    </div>
                  </div>
                </div>
              )}
            </div>

            <div className="border-t border-border p-4 bg-sidebar flex justify-end gap-4">
              <button 
                onClick={() => {
                  const link = document.createElement('a');
                  link.href = `data:image/png;base64,${selectedItem.resultImageData}`;
                  link.download = `humanized_${selectedItem.filename}`;
                  link.click();
                }}
                className="px-4 py-2 bg-primary text-black font-bold uppercase hover:bg-primary/80 transition-colors text-sm"
              >
                [ EXPORT ]
              </button>
              <button 
                onClick={() => handleDelete(selectedItem.id)}
                className="px-4 py-2 border border-destructive text-destructive font-bold uppercase hover:bg-destructive hover:text-black transition-colors text-sm"
              >
                [ PURGE ]
              </button>
            </div>
          </div>
        </div>
      )}
    </Layout>
  );
}
