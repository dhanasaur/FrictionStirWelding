import React, { useState, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import axios from 'axios';
import { Upload, X, AlertCircle, CheckCircle, FileText, Activity, Hash, Layers } from 'lucide-react';
import { clsx } from 'clsx';
import { twMerge } from 'tailwind-merge';
import backgroundVideo from '../assets/background.mp4';

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

function cn(...inputs) {
    return twMerge(clsx(inputs));
}

export default function Predictor() {
    const [file, setFile] = useState(null);
    const [preview, setPreview] = useState(null);
    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(null);

    const onDrop = useCallback((acceptedFiles) => {
        const selectedFile = acceptedFiles[0];
        if (selectedFile) {
            setFile(selectedFile);
            setPreview(URL.createObjectURL(selectedFile));
            setResult(null);
            setError(null);
        }
    }, []);

    const { getRootProps, getInputProps, isDragActive } = useDropzone({
        onDrop,
        accept: {
            'image/jpeg': [],
            'image/png': [],
        },
        maxFiles: 1,
        multiple: false
    });

    const handleRemove = (e) => {
        e.stopPropagation();
        setFile(null);
        setPreview(null);
        setResult(null);
        setError(null);
    };

    const handlePredict = async () => {
        if (!file) return;

        setLoading(true);
        setError(null);

        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await axios.post(`${API_URL}/api/v1/predict`, formData, {
                headers: {
                    'Content-Type': 'multipart/form-data',
                },
            });
            setResult(response.data);
        } catch (err) {
            console.error(err);
            setError(err.response?.data?.detail || "Connection Error: Backend unreachable");
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="relative min-h-screen w-full flex items-center justify-center p-4 overflow-hidden font-sans">
            {/* Background Video */}
            <video
                autoPlay
                loop
                muted
                playsInline
                className="video-background opacity-60"
            >
                <source src={backgroundVideo} type="video/mp4" />
            </video>

            {/* Overlay Gradient for better text readability if video is bright, or just style */}
            <div className="fixed inset-0 bg-slate-900/50 -z-40" />

            {/* Main Glass Container */}
            <div className="glass-panel w-full max-w-5xl rounded-3xl p-1 animate-fade-in-up">
                <div className="bg-slate-950/30 rounded-[22px] border border-white/5 p-6 md:p-10 backdrop-blur-sm relative overflow-hidden">
                    {/* HUD Corner Accents */}
                    <div className="absolute top-0 left-0 w-8 h-8 border-l-2 border-t-2 border-indigo-500/50 rounded-tl-lg pointer-events-none"></div>
                    <div className="absolute top-0 right-0 w-8 h-8 border-r-2 border-t-2 border-indigo-500/50 rounded-tr-lg pointer-events-none"></div>
                    <div className="absolute bottom-0 left-0 w-8 h-8 border-l-2 border-b-2 border-indigo-500/50 rounded-bl-lg pointer-events-none"></div>
                    <div className="absolute bottom-0 right-0 w-8 h-8 border-r-2 border-b-2 border-indigo-500/50 rounded-br-lg pointer-events-none"></div>

                    {/* Decorative Header */}
                    <div className="mb-8 flex items-center justify-between">
                        <div className="flex items-center gap-3">
                            <div className="h-2 w-2 rounded-full bg-indigo-500 animate-pulse" />
                            <h1 className="text-xl md:text-2xl font-light tracking-wide text-white/90">
                                UTS <span className="font-bold text-indigo-400">PREDICTOR</span>
                            </h1>
                        </div>
                        <div className="flex gap-2 text-[10px] font-mono uppercase tracking-widest text-slate-400">
                            <span>Sys.Online</span>
                            <span className="text-emerald-400">●</span>
                        </div>
                    </div>

                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 lg:gap-12">
                        {/* Dropzone Column */}
                        <div className="space-y-4">
                            {!file ? (
                                <div
                                    {...getRootProps()}
                                    className={cn(
                                        "group relative h-72 md:h-96 flex flex-col items-center justify-center cursor-pointer transition-all duration-300",
                                        "rounded-xl border-2 border-dashed border-slate-700/50 bg-slate-900/20 hover:bg-slate-800/30 hover:border-indigo-500/50 hover:shadow-[0_0_20px_rgba(99,102,241,0.1)]",
                                        isDragActive && "border-indigo-500 bg-indigo-500/10 scale-[1.01]"
                                    )}
                                >
                                    <input {...getInputProps()} />

                                    {/* Scanning Beam Effect */}
                                    <div className="absolute inset-0 z-20 pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity duration-300 overflow-hidden rounded-xl">
                                        <div className="w-full h-[2px] bg-gradient-to-r from-transparent via-blue-400 to-transparent shadow-[0_0_10px_rgba(59,130,246,0.6)] animate-scan" />
                                    </div>

                                    {/* Animated Circle Background */}
                                    <div className="absolute inset-0 flex items-center justify-center pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity duration-500">
                                        <div className="w-40 h-40 bg-indigo-500/10 rounded-full blur-2xl animate-pulse" />
                                    </div>

                                    <div className="relative z-10 flex flex-col items-center space-y-6 text-center p-4">
                                        <div className="p-4 rounded-full bg-slate-800/50 group-hover:bg-indigo-500/20 transition-colors duration-300 group-hover:scale-110">
                                            <Upload className={cn("h-8 w-8", isDragActive ? "text-indigo-400" : "text-slate-400 group-hover:text-indigo-300")} strokeWidth={1.5} />
                                        </div>
                                        <div className="space-y-2">
                                            <p className="text-sm font-medium text-slate-300 group-hover:text-white transition-colors">
                                                {isDragActive ? "Release to Initialize" : "Drag & Drop Image Analysis"}
                                            </p>
                                            <p className="text-xs text-slate-500 group-hover:text-slate-400 max-w-[200px] mx-auto leading-relaxed">
                                                Upload target microstructure (JPEG/PNG)
                                            </p>
                                        </div>
                                    </div>
                                </div>
                            ) : (
                                <div className="relative h-72 md:h-96 rounded-xl overflow-hidden group shadow-2xl border border-slate-700/30">
                                    <img src={preview} alt="Preview" className="w-full h-full object-cover transition-transform duration-700 group-hover:scale-105" />
                                    <div className="absolute inset-0 bg-gradient-to-t from-slate-950 via-transparent to-transparent opacity-80" />

                                    {/* Status Badge */}
                                    <div className="absolute top-4 left-4 flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-950/60 backdrop-blur-md border border-white/10">
                                        <div className={cn("w-1.5 h-1.5 rounded-full animate-pulse", loading ? "bg-amber-400" : "bg-emerald-400")}></div>
                                        <span className="text-[10px] font-mono text-white/80 uppercase tracking-wider">
                                            {loading ? "Analyzing..." : "Image Locked"}
                                        </span>
                                    </div>

                                    {!loading && (
                                        <button
                                            onClick={handleRemove}
                                            className="absolute top-4 right-4 p-2 rounded-full bg-slate-950/60 backdrop-blur-md border border-white/10 text-slate-400 hover:text-white hover:bg-red-500/20 hover:border-red-500/30 transition-all"
                                        >
                                            <X className="h-4 w-4" />
                                        </button>
                                    )}
                                </div>
                            )}

                            {/* Execute Button */}
                            {file && !loading && (
                                <button
                                    onClick={handlePredict}
                                    className="w-full group relative overflow-hidden rounded-xl bg-indigo-600/20 hover:bg-indigo-600/30 border border-indigo-500/30 px-6 py-4 transition-all duration-300 active:scale-[0.98] animate-fade-in-up"
                                >
                                    <div className="absolute inset-0 flex items-center justify-center opacity-0 group-hover:opacity-100 transition-opacity duration-300">
                                        <div className="w-full h-full bg-gradient-to-r from-transparent via-indigo-500/10 to-transparent translate-x-[-100%] group-hover:translate-x-[100%] transition-transform duration-1000" />
                                    </div>
                                    <span className="relative flex items-center justify-center gap-3 text-sm font-semibold text-indigo-100 tracking-wider uppercase">
                                        <Activity className="h-4 w-4" />
                                        Run Prediction Sequence
                                    </span>
                                </button>
                            )}
                        </div>

                        {/* Results Column */}
                        <div className="flex flex-col justify-center">
                            {result ? (
                                <div className="space-y-6 animate-scale-in">
                                    <div className="relative overflow-hidden rounded-2xl bg-gradient-to-br from-indigo-500/10 to-purple-500/10 border border-indigo-500/20 p-8 text-center group hover:bg-indigo-500/5 transition-colors duration-500">
                                        <div className="absolute top-0 right-0 p-4 opacity-50">
                                            <Hash className="h-12 w-12 text-indigo-500/10" />
                                        </div>

                                        <h3 className="text-xs font-mono text-indigo-300 uppercase tracking-[0.2em] mb-4">Predicted Interface Strength</h3>
                                        <div className="relative inline-block">
                                            <span className="text-5xl md:text-7xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-white via-indigo-200 to-indigo-400 tracking-tighter filter drop-shadow-[0_0_10px_rgba(99,102,241,0.3)]">
                                                {result.predicted_uts_mpa.toFixed(2)}
                                            </span>
                                            <span className="absolute -right-8 top-0 text-xs font-mono text-slate-500 uppercase rotate-90 origin-left">MPa</span>
                                        </div>

                                        <div className="mt-6 flex justify-center gap-4 text-xs font-mono text-indigo-200/60">
                                            <span className="px-2 py-1 rounded bg-indigo-500/10 border border-indigo-500/20">Model: v1.0.4</span>
                                        </div>
                                    </div>

                                    <div className="grid grid-cols-2 gap-4">
                                        <div className="rounded-xl bg-slate-900/40 border border-white/5 p-4 hover:border-indigo-500/30 transition-colors">
                                            <div className="flex items-center gap-2 mb-2 text-slate-400">
                                                <Layers className="h-4 w-4" />
                                                <span className="text-[10px] uppercase tracking-wider">Structure ID</span>
                                            </div>
                                            <div className="text-lg text-slate-200 font-mono">X-7742</div>
                                        </div>
                                        <div className="rounded-xl bg-slate-900/40 border border-white/5 p-4 hover:border-indigo-500/30 transition-colors">
                                            <div className="flex items-center gap-2 mb-2 text-slate-400">
                                                <Activity className="h-4 w-4" />
                                                <span className="text-[10px] uppercase tracking-wider">Processing</span>
                                            </div>
                                            <div className="text-lg text-slate-200 font-mono">0.42s</div>
                                        </div>
                                    </div>

                                    <div className="flex justify-end mt-4">
                                        <button
                                            onClick={(e) => { handleRemove(e); setResult(null); }}
                                            className="text-xs font-mono text-slate-500 hover:text-indigo-400 uppercase tracking-widest transition-colors"
                                        >
                                            Reset Analysis
                                        </button>
                                    </div>
                                </div>
                            ) : (
                                <div className="h-full flex flex-col items-center justify-center text-center p-8 opacity-40">
                                    <div className="relative w-24 h-24 mb-6 flex items-center justify-center">
                                        <div className="absolute inset-0 rounded-full border border-slate-700/50"></div>
                                        <div className="absolute inset-0 rounded-full border-t border-indigo-500/30 animate-radar"></div>
                                        <div className="absolute inset-0 rounded-full bg-[conic-gradient(transparent_0deg,rgba(99,102,241,0.1)_360deg)] animate-radar opacity-30"></div>
                                        <div className="h-1 w-1 bg-indigo-500 rounded-full shadow-[0_0_10px_rgba(99,102,241,0.5)] z-10"></div>
                                    </div>
                                    <p className="text-sm font-mono text-slate-500 tracking-wider uppercase max-w-[200px]">
                                        Awaiting Data Input for Analysis
                                    </p>
                                </div>
                            )}

                            {error && (
                                <div className="mt-4 p-4 rounded-xl bg-red-500/10 border border-red-500/20 flex items-center gap-3 text-red-400 animate-fade-in-up">
                                    <AlertCircle className="h-5 w-5 flex-shrink-0" />
                                    <span className="text-sm">{error}</span>
                                </div>
                            )}
                        </div>
                    </div>
                </div>
            </div>
        </div>
    );
}
