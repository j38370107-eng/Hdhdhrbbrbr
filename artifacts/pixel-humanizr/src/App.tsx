import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { Route, Switch, Router as WouterRouter } from 'wouter';
import Home from '@/pages/home';
import Gallery from '@/pages/gallery';

const queryClient = new QueryClient();

function NotFound() {
  return (
    <div className="min-h-screen w-full flex flex-col items-center justify-center bg-background text-primary crt-flicker font-mono">
      <div className="text-center p-8 border border-primary max-w-md w-full bg-card shadow-[0_0_30px_rgba(57,255,20,0.15)]">
        <h1 className="text-6xl font-bold mb-4">404</h1>
        <p className="text-lg uppercase tracking-widest mb-8 border-b border-border pb-4">
          SYS_ERR: SECTOR_NOT_FOUND
        </p>
        <div className="text-xs text-muted-foreground text-left mb-8 space-y-2">
          <p>{">"} TRACING ALLOCATION TABLE...</p>
          <p>{">"} MEMORY BLOCK CORRUPTED</p>
          <p>{">"} ATTEMPTING TO RECOVER...</p>
          <p className="text-destructive animate-pulse">{">"} FAILED</p>
        </div>
        <a 
          href="/" 
          className="inline-block border border-primary text-primary px-6 py-2 uppercase hover:bg-primary hover:text-black transition-colors"
        >
          [ RETURN_TO_BASE ]
        </a>
      </div>
    </div>
  );
}

function Router() {
  return (
    <Switch>
      <Route path="/" component={Home} />
      <Route path="/gallery" component={Gallery} />
      <Route component={NotFound} />
    </Switch>
  );
}

function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <WouterRouter base={import.meta.env.BASE_URL.replace(/\/$/, '')}>
        <Router />
      </WouterRouter>
    </QueryClientProvider>
  );
}

export default App;
