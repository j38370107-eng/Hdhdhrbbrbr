import { useState, useRef, useEffect, MouseEvent as ReactMouseEvent, TouchEvent as ReactTouchEvent } from 'react';

interface BeforeAfterSliderProps {
  beforeImage: string;
  afterImage: string;
}

export function BeforeAfterSlider({ beforeImage, afterImage }: BeforeAfterSliderProps) {
  const [position, setPosition] = useState(50);
  const containerRef = useRef<HTMLDivElement>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleMove = (clientX: number) => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(clientX - rect.left, rect.width));
    const percent = (x / rect.width) * 100;
    setPosition(percent);
  };

  const onMouseMove = (e: MouseEvent) => {
    if (!isDragging) return;
    handleMove(e.clientX);
  };

  const onTouchMove = (e: TouchEvent) => {
    if (!isDragging) return;
    handleMove(e.touches[0].clientX);
  };

  const onMouseUp = () => {
    setIsDragging(false);
  };

  useEffect(() => {
    if (isDragging) {
      window.addEventListener('mousemove', onMouseMove);
      window.addEventListener('mouseup', onMouseUp);
      window.addEventListener('touchmove', onTouchMove);
      window.addEventListener('touchend', onMouseUp);
    } else {
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup', onMouseUp);
      window.removeEventListener('touchmove', onTouchMove);
      window.removeEventListener('touchend', onMouseUp);
    }
    return () => {
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup', onMouseUp);
      window.removeEventListener('touchmove', onTouchMove);
      window.removeEventListener('touchend', onMouseUp);
    };
  }, [isDragging]);

  return (
    <div 
      className="relative w-full aspect-square md:aspect-video max-h-[70vh] bg-black border-2 border-border overflow-hidden select-none"
      ref={containerRef}
      onMouseDown={(e: ReactMouseEvent) => {
        setIsDragging(true);
        handleMove(e.clientX);
      }}
      onTouchStart={(e: ReactTouchEvent) => {
        setIsDragging(true);
        handleMove(e.touches[0].clientX);
      }}
    >
      {/* After image (background) */}
      <div 
        className="absolute inset-0"
        style={{
          backgroundImage: `url(${afterImage})`,
          backgroundSize: 'contain',
          backgroundPosition: 'center',
          backgroundRepeat: 'no-repeat',
          imageRendering: 'pixelated'
        }}
      />
      
      {/* Before image (foreground, clipped) */}
      <div 
        className="absolute inset-0 border-r-2 border-primary"
        style={{
          clipPath: `polygon(0 0, ${position}% 0, ${position}% 100%, 0 100%)`,
          backgroundImage: `url(${beforeImage})`,
          backgroundSize: 'contain',
          backgroundPosition: 'center',
          backgroundRepeat: 'no-repeat',
          imageRendering: 'pixelated'
        }}
      />

      {/* Slider Handle */}
      <div 
        className="absolute top-0 bottom-0 w-1 bg-primary cursor-col-resize z-10 flex items-center justify-center -ml-0.5 shadow-[0_0_10px_rgba(57,255,20,0.8)]"
        style={{ left: `${position}%` }}
      >
        <div className="h-8 w-4 bg-primary rounded-sm flex items-center justify-center gap-0.5">
          <div className="w-px h-4 bg-background" />
          <div className="w-px h-4 bg-background" />
        </div>
      </div>

      {/* Labels */}
      <div className="absolute top-4 left-4 bg-background/80 text-primary border border-primary px-2 py-1 text-xs font-bold pointer-events-none">
        ORIGINAL
      </div>
      <div className="absolute top-4 right-4 bg-primary text-primary-foreground border border-primary px-2 py-1 text-xs font-bold pointer-events-none">
        HUMANIZED
      </div>
    </div>
  );
}
