import { useEffect, useRef } from "react";

interface TerminalLogProps {
  logs: string[];
}

export function TerminalLog({ logs }: TerminalLogProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (containerRef.current) {
      containerRef.current.scrollTop = containerRef.current.scrollHeight;
    }
  }, [logs]);

  return (
    <div 
      ref={containerRef}
      className="bg-black/50 border border-border p-4 font-mono text-xs text-primary h-48 overflow-y-auto"
    >
      {logs.length === 0 ? (
        <div className="text-muted-foreground italic">WAITING FOR INPUT...</div>
      ) : (
        logs.map((log, index) => (
          <div key={index} className="terminal-log-entry mb-1 break-all">
            {log}
          </div>
        ))
      )}
      <div className="animate-pulse inline-block w-2 h-3 bg-primary ml-4" />
    </div>
  );
}
