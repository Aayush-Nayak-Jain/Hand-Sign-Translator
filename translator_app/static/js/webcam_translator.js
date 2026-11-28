/**
 * Real-Time Sign Language to Text Camera Client
 */

document.addEventListener("DOMContentLoaded", () => {
    const video = document.getElementById("webcamVideo");
    const canvas = document.getElementById("captureCanvas");
    const ctx = canvas.getContext("2d");
    const overlayCanvas = document.getElementById("overlayCanvas");
    const overlayCtx = overlayCanvas ? overlayCanvas.getContext("2d") : null;
    const placeholder = document.getElementById("cameraPlaceholder");
    const btnToggle = document.getElementById("btnToggleCamera");
    const statusDot = document.getElementById("statusIndicator");
    const statusText = document.getElementById("statusText");
    const fpsBadge = document.getElementById("fpsBadge");

    // Standard MediaPipe 21 Hand Connections
    const HAND_CONNECTIONS = [
        [0, 1], [1, 2], [2, 3], [3, 4],        // Thumb
        [0, 5], [5, 6], [6, 7], [7, 8],        // Index
        [9, 10], [10, 11], [11, 12],           // Middle
        [13, 14], [14, 15], [15, 16],          // Ring
        [0, 17], [17, 18], [18, 19], [19, 20], // Pinky
        [5, 9], [9, 13], [13, 17]              // Palm
    ];

    const hudLetter = document.getElementById("hudLetter");
    const hudConfidenceText = document.getElementById("hudConfidenceText");
    const hudConfidenceBar = document.getElementById("hudConfidenceBar");
    const hudHand = document.getElementById("hudHand");
    const hudStatusTag = document.getElementById("hudStatusTag");

    const transcriptBox = document.getElementById("transcriptBox");
    const btnSpace = document.getElementById("btnActionSpace");
    const btnBackspace = document.getElementById("btnActionBackspace");
    const btnClear = document.getElementById("btnActionClear");
    const btnExport = document.getElementById("btnExportTranscript");

    const photoInput = document.getElementById("photoInput");
    const uploadStatus = document.getElementById("uploadStatus");

    let isStreaming = false;
    let streamRef = null;
    let requestInFlight = false;
    let loopInterval = null;
    let lastTime = performance.now();
    let frameCount = 0;
    let currentAccumulatedText = "";

    async function startCamera() {
        try {
            statusText.textContent = "Connecting...";
            const stream = await navigator.mediaDevices.getUserMedia({
                video: {
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                    facingMode: "user",
                },
                audio: false,
            });

            streamRef = stream;
            video.srcObject = stream;
            await video.play();

            canvas.width = 640;
            canvas.height = 480;

            if (overlayCanvas) {
                overlayCanvas.width = 640;
                overlayCanvas.height = 480;
                overlayCanvas.style.display = "block";
            }

            video.style.display = "block";
            placeholder.style.display = "none";
            isStreaming = true;

            btnToggle.textContent = "⏹ Stop Camera Stream";
            btnToggle.classList.remove("btn-primary");
            btnToggle.classList.add("btn-secondary");

            statusDot.className = "status-dot active";
            statusText.textContent = "Live Recognition";

            lastTime = performance.now();
            frameCount = 0;

            // Loop cadence ~10 FPS (every 100ms)
            loopInterval = setInterval(processCurrentFrame, 100);
        } catch (err) {
            console.error("Camera access error:", err);
            statusText.textContent = "Camera Denied";
            alert("Camera access denied or device not found. Please verify browser camera permissions.");
        }
    }

    function stopCamera() {
        if (loopInterval) {
            clearInterval(loopInterval);
            loopInterval = null;
        }

        if (streamRef) {
            streamRef.getTracks().forEach(track => track.stop());
            streamRef = null;
        }

        if (overlayCtx && overlayCanvas) {
            overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
            overlayCanvas.style.display = "none";
        }

        video.pause();
        video.srcObject = null;
        video.style.display = "none";
        placeholder.style.display = "flex";
        isStreaming = false;

        btnToggle.textContent = "🎥 Start Live Camera";
        btnToggle.classList.remove("btn-secondary");
        btnToggle.classList.add("btn-primary");

        statusDot.className = "status-dot paused";
        statusText.textContent = "Camera Idle";
        fpsBadge.textContent = "FPS: --";

        hudLetter.textContent = "--";
        hudConfidenceText.textContent = "0%";
        hudConfidenceBar.style.width = "0%";
        hudHand.textContent = "--";
        hudStatusTag.className = "tag-status";
        hudStatusTag.textContent = "Waiting for hand";
    }

    async function processCurrentFrame() {
        if (!isStreaming || requestInFlight || !video.videoWidth) {
            return;
        }

        requestInFlight = true;

        try {
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            const dataUrl = canvas.toDataURL("image/jpeg", 0.65);

            const res = await fetch("/api/predict-frame/", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ image: dataUrl }),
            });

            const data = await res.json();
            if (data.success) {
                updateRecognitionHUD(data);
                if (data.accumulated_text !== undefined) {
                    updateTranscript(data.accumulated_text);
                }

                // Render live hand points and skeletal tracking
                drawHandpoints(data.landmarks, data.letter, data.is_confident, data.bounding_box);

                // FPS calculation
                frameCount++;
                const now = performance.now();
                if (now - lastTime >= 1000) {
                    const fps = ((frameCount * 1000) / (now - lastTime)).toFixed(1);
                    fpsBadge.textContent = `FPS: ${fps}`;
                    frameCount = 0;
                    lastTime = now;
                }
            }
        } catch (err) {
            console.error("Inference frame error:", err);
        } finally {
            requestInFlight = false;
        }
    }

    function drawHandpoints(landmarks, letter, isConfident, boundingBox) {
        if (!overlayCtx || !overlayCanvas) return;
        overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

        if (!landmarks || landmarks.length !== 21) {
            return;
        }

        const w = overlayCanvas.width;
        const h = overlayCanvas.height;

        // Map normalized 3D landmarks to mirrored 2D coordinates for natural selfie alignment
        const pts = landmarks.map(lm => ({
            x: (1.0 - lm[0]) * w,
            y: lm[1] * h,
        }));

        // 1. Draw hand skeletal bone connections
        overlayCtx.lineWidth = 3;
        overlayCtx.lineCap = "round";
        overlayCtx.lineJoin = "round";
        overlayCtx.strokeStyle = isConfident ? "rgba(0, 230, 115, 0.85)" : "rgba(245, 158, 11, 0.80)";

        for (const [sIdx, eIdx] of HAND_CONNECTIONS) {
            if (pts[sIdx] && pts[eIdx]) {
                overlayCtx.beginPath();
                overlayCtx.moveTo(pts[sIdx].x, pts[sIdx].y);
                overlayCtx.lineTo(pts[eIdx].x, pts[eIdx].y);
                overlayCtx.stroke();
            }
        }

        // 2. Draw 21 handpoint joint nodes
        const FINGERTIPS = [4, 8, 12, 16, 20];
        pts.forEach((pt, idx) => {
            const isTip = FINGERTIPS.includes(idx);
            const radius = isTip ? 6.5 : 4.5;

            // Outer white ring
            overlayCtx.beginPath();
            overlayCtx.arc(pt.x, pt.y, radius + 1.5, 0, Math.PI * 2);
            overlayCtx.fillStyle = "rgba(255, 255, 255, 0.95)";
            overlayCtx.fill();

            // Inner colored node
            overlayCtx.beginPath();
            overlayCtx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
            if (isTip) {
                overlayCtx.fillStyle = "#FF7A00"; // Coral/orange for fingertips
            } else if (idx === 0) {
                overlayCtx.fillStyle = "#38BDF8"; // Cyan for wrist
            } else {
                overlayCtx.fillStyle = isConfident ? "#00E676" : "#FBBF24"; // Green or Amber
            }
            overlayCtx.fill();
        });

        // 3. Draw sign letter badge directly tracking above the hand
        if (letter && letter !== "?") {
            let minY = h;
            let centerX = 0;
            pts.forEach(p => {
                if (p.y < minY) minY = p.y;
                centerX += p.x;
            });
            centerX /= pts.length;

            const badgeY = Math.max(28, minY - 18);
            const badgeText = `Sign: ${letter}`;

            overlayCtx.font = "bold 15px 'Inter', sans-serif";
            const textMetrics = overlayCtx.measureText(badgeText);
            const badgeW = textMetrics.width + 16;
            const badgeH = 26;
            const badgeX = Math.max(10, Math.min(w - badgeW - 10, centerX - badgeW / 2));

            // Badge Background
            overlayCtx.fillStyle = "rgba(15, 23, 42, 0.88)";
            overlayCtx.beginPath();
            overlayCtx.roundRect(badgeX, badgeY - badgeH + 6, badgeW, badgeH, 6);
            overlayCtx.fill();

            overlayCtx.strokeStyle = isConfident ? "#00E676" : "#FBBF24";
            overlayCtx.lineWidth = 1.5;
            overlayCtx.stroke();

            // Badge Text
            overlayCtx.fillStyle = isConfident ? "#34D399" : "#FBBF24";
            overlayCtx.fillText(badgeText, badgeX + 8, badgeY);
        }
    }

    function updateRecognitionHUD(data) {
        if (data.letter) {
            hudLetter.textContent = data.letter;
            const pct = Math.round(data.confidence * 100);
            hudConfidenceText.textContent = `${pct}%`;
            hudConfidenceBar.style.width = `${pct}%`;

            if (data.is_confident) {
                hudConfidenceBar.style.backgroundColor = "#10B981"; // Emerald
                hudStatusTag.className = "tag-status confident";
                hudStatusTag.textContent = "Confirmed Sign";
            } else {
                hudConfidenceBar.style.backgroundColor = "#F59E0B"; // Amber
                hudStatusTag.className = "tag-status";
                hudStatusTag.textContent = "Hold Sign Steady";
            }

            hudHand.textContent = data.handedness || "Detected";
        } else {
            hudLetter.textContent = "--";
            hudConfidenceText.textContent = "0%";
            hudConfidenceBar.style.width = "0%";
            hudHand.textContent = "No Hand";
            hudStatusTag.className = "tag-status";
            hudStatusTag.textContent = "Bring hand into view";
        }
    }

    function updateTranscript(text) {
        currentAccumulatedText = text || "";
        if (currentAccumulatedText) {
            transcriptBox.textContent = currentAccumulatedText;
        } else {
            transcriptBox.innerHTML = '<span class="transcript-placeholder">(Hold sign for ~0.5s to type letter...)</span>';
        }
    }

    async function sendAction(actionType) {
        try {
            const res = await fetch("/api/predict-frame/", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ action: actionType }),
            });
            const data = await res.json();
            if (data.success) {
                updateTranscript(data.accumulated_text);
            }
        } catch (err) {
            console.error(`Error sending action ${actionType}:`, err);
        }
    }

    // Toggle camera button
    btnToggle.addEventListener("click", () => {
        if (isStreaming) {
            stopCamera();
        } else {
            startCamera();
        }
    });

    // Transcript action buttons
    btnSpace.addEventListener("click", () => sendAction("space"));
    btnBackspace.addEventListener("click", () => sendAction("backspace"));
    btnClear.addEventListener("click", () => sendAction("clear"));

    // Keyboard shortcuts
    document.addEventListener("keydown", (e) => {
        // Only if not focusing on an input element
        if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;

        if (e.code === "Space") {
            e.preventDefault();
            sendAction("space");
        } else if (e.code === "Backspace") {
            e.preventDefault();
            sendAction("backspace");
        }
    });

    // Export transcript
    btnExport.addEventListener("click", () => {
        if (!currentAccumulatedText) {
            alert("No text to export yet. Perform signs to build a transcript.");
            return;
        }
        const blob = new Blob([currentAccumulatedText], { type: "text/plain;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `asl_transcript_${Date.now()}.txt`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    });

    // Save to History button for authenticated users
    const btnSaveHistory = document.getElementById("btnSaveHistory");
    if (btnSaveHistory) {
        btnSaveHistory.addEventListener("click", async () => {
            if (!currentAccumulatedText || !currentAccumulatedText.trim()) {
                alert("No translated text to save yet. Perform signs to build a sentence first.");
                return;
            }
            btnSaveHistory.disabled = true;
            btnSaveHistory.textContent = "Saving...";
            try {
                const res = await fetch("/api/save-history/", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        content: currentAccumulatedText.trim(),
                        mode: "sign_to_text",
                    }),
                });
                const data = await res.json();
                if (data.success) {
                    btnSaveHistory.textContent = "✓ Saved to History!";
                    setTimeout(() => {
                        btnSaveHistory.textContent = "⭐ Save to Translation History";
                        btnSaveHistory.disabled = false;
                    }, 2500);
                } else {
                    alert("Error saving: " + (data.error || "Please log in"));
                    btnSaveHistory.textContent = "⭐ Save to Translation History";
                    btnSaveHistory.disabled = false;
                }
            } catch (err) {
                console.error("Save history error:", err);
                btnSaveHistory.textContent = "⭐ Save to Translation History";
                btnSaveHistory.disabled = false;
            }
        });
    }

    // Static Photo Upload Fallback
    if (photoInput) {
        photoInput.addEventListener("change", async (e) => {
            const file = e.target.files[0];
            if (!file) return;

            uploadStatus.textContent = "Analyzing image...";
            const formData = new FormData();
            formData.append("image_file", file);

            try {
                const res = await fetch("/api/predict-image/", {
                    method: "POST",
                    body: formData,
                });
                const data = await res.json();
                if (data.success && data.letter) {
                    updateRecognitionHUD(data);
                    uploadStatus.textContent = `Detected: Letter "${data.letter}" (${Math.round(data.confidence * 100)}%)`;
                } else {
                    uploadStatus.textContent = "No hand detected in uploaded image.";
                }
            } catch (err) {
                console.error("Upload error:", err);
                uploadStatus.textContent = "Analysis failed.";
            }
        });
    }
});
