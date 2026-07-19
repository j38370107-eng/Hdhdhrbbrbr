import { ReactNode } from "react";
import { Link, useLocation } from "wouter";

export function Layout({ children }: { children: ReactNode }) {
  const [location] = useLocation();

  return (
    <div className="min-h-screen w-full flex flex-col crt-flicker">
      <header className="border-b border-border p-4 flex items-center justify-between bg-sidebar">
        <div className="flex items-center gap-4">
          <div className="font-bold text-xl tracking-tighter">
            <span className="text-primary-foreground bg-primary px-2 py-1 mr-2">SYS</span>
            PIXEL_HUMANIZR_ULTRA
          </div>
          <nav className="hidden md:flex items-center gap-6 ml-8">
            <Link 
              href="/" 
              className={`text-sm uppercase tracking-widest hover:text-primary transition-colors ${
                location === "/" ? "text-primary border-b border-primary" : "text-muted-foreground"
              }`}
            >
              [ WORKSHOP ]
            </Link>
            <Link 
              href="/gallery" 
              className={`text-sm uppercase tracking-widest hover:text-primary transition-colors ${
                location === "/gallery" ? "text-primary border-b border-primary" : "text-muted-foreground"
              }`}
            >
              [ ARCHIVE ]
            </Link>
          </nav>
        </div>
        <div className="text-xs text-muted-foreground flex items-center gap-2">
          <div className="w-2 h-2 rounded-full bg-primary animate-pulse" />
          STATUS: ONLINE
        </div>
      </header>

      {/* Mobile nav */}
      <nav className="md:hidden border-b border-border p-2 flex items-center gap-4 bg-sidebar/50">
        <Link 
          href="/" 
          className={`text-xs uppercase tracking-widest ${
            location === "/" ? "text-primary" : "text-muted-foreground"
          }`}
        >
          [ WORKSHOP ]
        </Link>
        <Link 
          href="/gallery" 
          className={`text-xs uppercase tracking-widest ${
            location === "/gallery" ? "text-primary" : "text-muted-foreground"
          }`}
        >
          [ ARCHIVE ]
        </Link>
      </nav>

      <main className="flex-1 p-4 md:p-8 flex flex-col max-w-7xl mx-auto w-full">
        {children}
      </main>
    </div>
  );
}
