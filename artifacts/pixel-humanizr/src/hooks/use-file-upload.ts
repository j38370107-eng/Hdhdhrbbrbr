import React, { useCallback, useState } from "react";

interface UseFileUploadResult {
  isDragging: boolean;
  base64Image: string | null;
  filename: string | null;
  error: string | null;
  onDragOver: (e: React.DragEvent) => void;
  onDragLeave: (e: React.DragEvent) => void;
  onDrop: (e: React.DragEvent) => void;
  onFileInput: (e: React.ChangeEvent<HTMLInputElement>) => void;
  reset: () => void;
}

export function useFileUpload(): UseFileUploadResult {
  const [isDragging, setIsDragging] = useState(false);
  const [base64Image, setBase64Image] = useState<string | null>(null);
  const [filename, setFilename] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const processFile = useCallback((file: File) => {
    setError(null);
    if (!file.type.startsWith("image/")) {
      setError("ERR: INVALID_FILE_TYPE. EXPECTED IMAGE.");
      return;
    }
    
    const reader = new FileReader();
    reader.onload = (event) => {
      const result = event.target?.result as string;
      if (result) {
        // Just extract the base64 part if it contains the data url prefix
        // actually the API might need the data URL prefix if it expects base64 PNG, 
        // let's keep it complete or strip it depending on what the API expects.
        // Assuming API expects base64 WITH data prefix or can handle it.
        // The instructions say "Base64-encoded PNG image data"
        const base64Data = result.split(',')[1] || result;
        setBase64Image(base64Data);
        setFilename(file.name);
      }
    };
    reader.onerror = () => {
      setError("ERR: FILE_READ_FAILED.");
    };
    reader.readAsDataURL(file);
  }, []);

  const onDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  const onDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  }, []);

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      processFile(e.dataTransfer.files[0]);
    }
  }, [processFile]);

  const onFileInput = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      processFile(e.target.files[0]);
    }
  }, [processFile]);

  const reset = useCallback(() => {
    setBase64Image(null);
    setFilename(null);
    setError(null);
    setIsDragging(false);
  }, []);

  return {
    isDragging,
    base64Image,
    filename,
    error,
    onDragOver,
    onDragLeave,
    onDrop,
    onFileInput,
    reset
  };
}
