import React, { useEffect, useRef } from 'react';
import backgroundVideo from '../assets/background.mp4';

const Background = () => {
    const videoRef = useRef(null);
    const parallaxRef = useRef(null);

    useEffect(() => {
        if (videoRef.current) {
            videoRef.current.playbackRate = 0.5; // Slow down physically
        }
    }, []);

    return (
        <div className="fixed inset-0 w-full h-full -z-50 overflow-hidden bg-slate-950">

            {/* Layer 1: Base Video (Microstructure Field Drift) */}
            <div className="absolute inset-[-5%] w-[110%] h-[110%]">
                <video
                    ref={videoRef}
                    autoPlay
                    loop
                    muted
                    playsInline
                    className="w-full h-full object-cover opacity-40 animate-drift-slow"
                >
                    <source src={backgroundVideo} type="video/mp4" />
                </video>
            </div>

            {/* Layer 2: Flow-Line Energy Breathing (Opacity Modulation) */}
            {/* We duplicate the video with a blend mode or different opacity keyframe to simulate "breathing" internal dynamics */}
            <div className="absolute inset-[-5%] w-[110%] h-[110%] mix-blend-overlay">
                <video
                    autoPlay
                    loop
                    muted
                    playsInline
                    className="w-full h-full object-cover opacity-20 animate-breathe-slow"
                >
                    <source src={backgroundVideo} type="video/mp4" />
                </video>
            </div>

            {/* Layer 3: Technical Vignette Stabilization */}
            <div className="absolute inset-0 bg-radial-gradient-vignette pointer-events-none" />

            {/* Layer 4: Technical Overlay Parallax (Grid/Grain) */}
            <div
                ref={parallaxRef}
                className="absolute inset-0 bg-[url('https://www.transparenttextures.com/patterns/cubes.png')] opacity-[0.03] animate-parallax-grain pointer-events-none"
            />

            {/* Gradient Overlay for Readability */}
            <div className="absolute inset-0 bg-gradient-to-t from-slate-900/90 via-slate-900/50 to-slate-900/30 pointer-events-none" />
        </div>
    );
};

export default Background;
