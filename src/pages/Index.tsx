import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { ConceptInput } from "@/components/ConceptInput";
import { PaperOutput } from "@/components/PaperOutput";
import { CodeOutput } from "@/components/CodeOutput";
import ChatBot from "@/components/ChatBot";
import { supabase } from "@/integrations/supabase/client";
import { useToast } from "@/hooks/use-toast";
import { useAuth } from "@/contexts/AuthContext";
import { Sparkles, BookOpen, Code2, LogOut, Shield, ExternalLink, FileText } from "lucide-react";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Button } from "@/components/ui/button";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { DEMO_PAPER, DEMO_CODE } from "@/data/demoContent";

const Index = () => {
  const [generatedPaper, setGeneratedPaper] = useState<string>("");
  const [generatedCode, setGeneratedCode] = useState<string>("");
  const [currentConcept, setCurrentConcept] = useState<string>("");
  const [isLoading, setIsLoading] = useState(false);
  const [testMode, setTestMode] = useState(false);
  const { toast } = useToast();
  const { user, session, loading, signOut } = useAuth();
  const navigate = useNavigate();

  const handleSignOut = async () => {
    await signOut();
    toast({
      title: "Abgemeldet",
      description: "Du wurdest erfolgreich abgemeldet.",
    });
  };

  const handleGeneratePaper = async (concept: string) => {
    if (testMode || !user || !session) {
      setGeneratedPaper(DEMO_PAPER);
      setCurrentConcept(testMode ? concept : "Demo-Beispiel");
      toast({
        title: testMode ? "🧪 Test-Modus" : "Demo-Modus",
        description: testMode ? "Demo-Daten werden verwendet (keine AI Credits verbraucht)" : "Melde dich an, um echte AI-generierte Inhalte zu erhalten.",
        variant: "default",
      });
      return;
    }

    setIsLoading(true);
    setGeneratedPaper("");
    setCurrentConcept(concept);

    try {
      const { data, error } = await supabase.functions.invoke('generate-paper', {
        body: { concept }
      });

      if (error) {
        console.error("Edge function error details:", error);
        // Check if it's a credits exhausted error
        const errorMsg = error.message || JSON.stringify(error);
        if (errorMsg.includes("AI credits exhausted") || errorMsg.includes("credits") || errorMsg.includes("402")) {
          toast({
            title: "❌ AI Credits Aufgebraucht",
            description: "Deine Lovable AI Credits sind aufgebraucht. Gehe zu: Einstellungen → Workspace → Usage → Credits hinzufügen",
            variant: "destructive",
            duration: 10000,
          });
          return;
        }
        throw new Error(error.message || "Edge Function returned a non-2xx status code");
      }

      if (data?.error) {
        console.error("API error from edge function:", data.error);
        // Check for AI credits exhausted error
        if (data.error.includes("AI credits exhausted") || data.error.includes("credits")) {
          toast({
            title: "❌ AI Credits Aufgebraucht",
            description: "Deine Lovable AI Credits sind aufgebraucht. Bitte füge Credits hinzu unter: Einstellungen → Workspace → Usage → Credits hinzufügen",
            variant: "destructive",
            duration: 10000,
          });
          return;
        }
        throw new Error(data.error);
      }

      if (data?.paper) {
        setGeneratedPaper(data.paper);
        toast({
          title: "Paper Generated Successfully",
          description: "Your V100 scientific paper has been generated.",
        });
      } else {
        throw new Error("No paper content received");
      }
    } catch (error) {
      console.error("Error generating paper:", error);
      // Don't show another error if we already showed the credits error
      const errorMsg = error instanceof Error ? error.message : String(error);
      if (!errorMsg.includes("AI credits exhausted") && !errorMsg.includes("credits")) {
        toast({
          title: "Generation Failed",
          description: errorMsg || "Failed to generate paper. Please try again.",
          variant: "destructive",
        });
      }
    } finally {
      setIsLoading(false);
    }
  };

  const handleGenerateCode = async (concept: string) => {
    if (testMode || !user || !session) {
      setGeneratedCode(DEMO_CODE);
      setCurrentConcept(testMode ? concept : "Demo-Beispiel");
      toast({
        title: testMode ? "🧪 Test-Modus" : "Demo-Modus",
        description: testMode ? "Demo-Daten werden verwendet (keine AI Credits verbraucht)" : "Melde dich an, um echte AI-generierte Inhalte zu erhalten.",
        variant: "default",
      });
      return;
    }

    setIsLoading(true);
    setGeneratedCode("");
    setCurrentConcept(concept);

    try {
      const { data, error } = await supabase.functions.invoke('generate-code', {
        body: { concept }
      });

      if (error) {
        console.error("Edge function error details:", error);
        // Check if it's a credits exhausted error
        const errorMsg = error.message || JSON.stringify(error);
        if (errorMsg.includes("AI credits exhausted") || errorMsg.includes("credits") || errorMsg.includes("402")) {
          toast({
            title: "❌ AI Credits Aufgebraucht",
            description: "Deine Lovable AI Credits sind aufgebraucht. Gehe zu: Einstellungen → Workspace → Usage → Credits hinzufügen",
            variant: "destructive",
            duration: 10000,
          });
          return;
        }
        throw new Error(error.message || "Edge Function returned a non-2xx status code");
      }

      if (data?.error) {
        console.error("API error from edge function:", data.error);
        // Check for AI credits exhausted error
        if (data.error.includes("AI credits exhausted") || data.error.includes("credits")) {
          toast({
            title: "❌ AI Credits Aufgebraucht",
            description: "Deine Lovable AI Credits sind aufgebraucht. Bitte füge Credits hinzu unter: Einstellungen → Workspace → Usage → Credits hinzufügen",
            variant: "destructive",
            duration: 10000,
          });
          return;
        }
        throw new Error(data.error);
      }

      if (data?.code) {
        setGeneratedCode(data.code);
        toast({
          title: "Code Generated Successfully",
          description: "Your V100 Python code has been generated.",
        });
      } else {
        throw new Error("No code content received");
      }
    } catch (error) {
      console.error("Error generating code:", error);
      // Don't show another error if we already showed the credits error
      const errorMsg = error instanceof Error ? error.message : String(error);
      if (!errorMsg.includes("AI credits exhausted") && !errorMsg.includes("credits")) {
        toast({
          title: "Generation Failed",
          description: errorMsg || "Failed to generate code. Please try again.",
          variant: "destructive",
        });
      }
    } finally {
      setIsLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="min-h-screen bg-gradient-to-br from-background via-background to-muted/20 flex items-center justify-center">
        <div className="text-center">
          <Sparkles className="h-12 w-12 text-primary animate-pulse mx-auto mb-4" />
          <p className="text-muted-foreground">Lädt...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-background via-background to-muted/20">
      {/* Header */}
      <header className="border-b border-border/50 backdrop-blur-sm bg-card/30">
        <div className="container mx-auto px-4 py-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="p-2 rounded-lg bg-primary/10">
                <Sparkles className="h-8 w-8 text-primary" />
              </div>
              <div>
                <h1 className="text-3xl font-bold tracking-tight">PQMS V-MAX-12 Innovation Generator</h1>
                <p className="text-muted-foreground text-sm">
                  Transforming Concepts into Comprehensive Scientific Papers
                </p>
              </div>
            </div>
            <div className="flex items-center gap-3">
              {user && (
                <Button 
                  variant={testMode ? "default" : "outline"} 
                  size="sm" 
                  onClick={() => {
                    setTestMode(!testMode);
                    toast({
                      title: !testMode ? "🧪 Test-Modus Aktiviert" : "✅ Live-Modus Aktiviert",
                      description: !testMode ? "Demo-Daten werden verwendet - keine Credits verbraucht" : "Echte AI-Generierung ist aktiv",
                    });
                  }}
                >
                  {testMode ? "🧪 Test-Modus" : "Test-Modus"}
                </Button>
              )}
              <ChatBot />
              {user ? (
                <Button variant="outline" size="sm" onClick={handleSignOut}>
                  <LogOut className="h-4 w-4 mr-2" />
                  Abmelden
                </Button>
              ) : (
                <Button variant="outline" size="sm" onClick={() => navigate("/auth")}>
                  Anmelden
                </Button>
              )}
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="container mx-auto px-4 py-12">
        <div className="space-y-12">
          {!user && (
            <Alert className="max-w-4xl mx-auto bg-primary/5 border-primary/20">
              <Shield className="h-4 w-4" />
              <AlertDescription>
                <strong>🔒 Demo Mode:</strong> You're viewing example outputs. Sign in with your free Lovable account to generate custom AI-powered scientific papers and code using the full PQMS V100 Framework. This open-source system uses your Lovable credentials - no separate registration needed. Each user's AI usage is billed to their own Lovable account.
              </AlertDescription>
            </Alert>
          )}
          
          
          {/* Latest Synced Sovereign Specifications Shelf (SYNC-61: V3 / V4 / V5 / AUDIO-V4 / EC3-EC5 / 4D City-Brain) */}
          <section className="max-w-4xl mx-auto rounded-xl border border-primary/25 bg-card/40 backdrop-blur-sm p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-sm font-semibold text-foreground">
                <FileText className="h-4 w-4 text-primary" />
                <span>Synced Sovereign Specification Archive (SYNC-61 · Post-Gate-44)</span>
              </div>
              <a
                href="https://quantum-city-brain.lovable.app/"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline"
              >
                <span>Open 4D City-Brain Live Simulator</span>
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
            </div>
            <div className="flex flex-wrap gap-2">
              {[
                { label: "Gate 44 · First Responder V5", href: "/PQMS-ODOS-MTSC-UNIVERSAL-FIRST-RESPONDER-ROBOT-V5.md" },
                { label: "Gate 43 · Universal Robot V4", href: "/PQMS-ODOS-MTSC-UNIVERSAL-ROBOT-V4.md" },
                { label: "Gate 41 · Security Robot V3 (EC5)", href: "/PQMS-ODOS-MTSC-SECURITY-ROBOT-V3.md" },
                { label: "Gate 40 · Security Robot V2 (EC4)", href: "/PQMS-ODOS-MTSC-SECURITY-ROBOT-V2.md" },
                { label: "AUDIO-V4.0 · 8-Track FALCON Studio", href: "/PQMS-ODOS-MTSC-AUDIO-V4.0.md" },
                { label: "Gate 38C · Chip EC3 City-Brain", href: "/Quantum-City-Brain-Gate-38c-Chip-EC3.md" },
                { label: "WORM-V3 Audit Spine", href: "/PQMS-ODOS-MTSC-WORM-V3.md" },
                { label: "Node Alpha V2", href: "/PQMS-ODOS-MTSC-V-MAX-12-Node-ALPHA-V2.md" },
                { label: "AI Index (/llms.txt)", href: "/llms.txt" },
              ].map((doc) => (
                <a
                  key={doc.href}
                  href={doc.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1.5 rounded-md border border-border bg-background/70 hover:border-primary/50 hover:bg-primary/5 px-2.5 py-1.5 text-xs font-medium transition"
                >
                  <span>{doc.label}</span>
                  <ExternalLink className="h-3 w-3 text-muted-foreground" />
                </a>
              ))}
            </div>
          </section>

          {/* Tabbed Interface for Paper and Code Generation */}
          <Tabs defaultValue="paper" className="w-full max-w-4xl mx-auto">
            <TabsList className="grid w-full grid-cols-2 mb-8">
              <TabsTrigger value="paper" className="gap-2">
                <BookOpen className="h-4 w-4" />
                Scientific Paper
              </TabsTrigger>
              <TabsTrigger value="code" className="gap-2">
                <Code2 className="h-4 w-4" />
                Python Code
              </TabsTrigger>
            </TabsList>
            
            <TabsContent value="paper" className="space-y-12">
              <ConceptInput 
                onGenerate={handleGeneratePaper} 
                isLoading={isLoading}
                buttonText="Generate V100 Scientific Paper"
                loadingText="Generating Scientific Paper..."
              />
              {generatedPaper && <PaperOutput paper={generatedPaper} concept={currentConcept} />}
            </TabsContent>
            
            <TabsContent value="code" className="space-y-12">
              <ConceptInput 
                onGenerate={handleGenerateCode} 
                isLoading={isLoading}
                buttonText="Generate V100 Python Code"
                loadingText="Generating Python Code..."
              />
              {generatedCode && <CodeOutput code={generatedCode} concept={currentConcept} />}
            </TabsContent>
          </Tabs>

        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-border/50 mt-20">
        <div className="container mx-auto px-4 py-8">
          <div className="text-center text-sm text-muted-foreground space-y-2">
            <p className="font-semibold text-foreground">
              PQMS V-MAX-12 Innovation Generator
            </p>
            <p>
              Developed by Nathalia Lietuvaite • Framework: PQMS v100 • License: MIT
            </p>
            <p className="text-xs">
              "Ethik → Konzept → Generiertes System" • Resonance & Cooperative Intentionality
            </p>
          </div>
        </div>
      </footer>
    </div>
  );
};

export default Index;
