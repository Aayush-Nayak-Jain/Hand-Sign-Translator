/**
 * Text-to-Sign Language Reverse Translation Client Logic
 */

document.addEventListener("DOMContentLoaded", () => {
    const textInput = document.getElementById("textInput");
    const btnTranslate = document.getElementById("btnTranslate");
    const cardsGrid = document.getElementById("cardsGrid");
    const charCountBadge = document.getElementById("charCountBadge");
    const stripImage = document.getElementById("stripImage");
    const stripPlaceholder = document.getElementById("stripPlaceholder");
    const btnDownloadStrip = document.getElementById("btnDownloadStrip");
    const presetBtns = document.querySelectorAll(".preset-btn");

    async function generateSigns(text) {
        const query = (text || "").trim();
        if (!query) {
            cardsGrid.innerHTML = '<div style="color: #64748B; font-style: italic;">Enter text above to preview sign cards.</div>';
            stripImage.style.display = "none";
            stripPlaceholder.style.display = "block";
            btnDownloadStrip.style.display = "none";
            charCountBadge.textContent = "0 characters";
            return;
        }

        try {
            btnTranslate.textContent = "Generating...";
            btnTranslate.disabled = true;

            const res = await fetch("/api/text-to-sign/", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text: query }),
            });

            const data = await res.json();
            if (!data.success) {
                alert("Translation failed: " + (data.error || "Unknown error"));
                return;
            }

            // Update character count
            charCountBadge.textContent = `${data.total_signs} sign${data.total_signs === 1 ? '' : 's'}`;

            // Render sign cards
            cardsGrid.innerHTML = "";
            if (data.cards.length === 0) {
                cardsGrid.innerHTML = '<div style="color: #94A3B8;">No valid letters (A-Z) found in input.</div>';
            } else {
                data.cards.forEach(card => {
                    const box = document.createElement("div");
                    box.className = "sign-card-box";

                    const img = document.createElement("img");
                    img.src = card.url;
                    img.alt = `Sign for ${card.character}`;
                    img.className = "sign-card-img";

                    const charLabel = document.createElement("div");
                    charLabel.className = "sign-card-char";
                    charLabel.textContent = card.character === " " ? "SPACE" : card.character;

                    box.appendChild(img);
                    box.appendChild(charLabel);
                    cardsGrid.appendChild(box);
                });
            }

            // Render composite filmstrip
            if (data.strip_image) {
                stripImage.src = data.strip_image;
                stripImage.style.display = "block";
                stripPlaceholder.style.display = "none";

                btnDownloadStrip.href = data.strip_image;
                btnDownloadStrip.download = `asl_translation_${query.slice(0, 10)}.png`;
                btnDownloadStrip.style.display = "inline-flex";
            } else {
                stripImage.style.display = "none";
                stripPlaceholder.style.display = "block";
                btnDownloadStrip.style.display = "none";
            }
        } catch (err) {
            console.error("Error generating signs:", err);
        } finally {
            btnTranslate.textContent = "Generate Signs";
            btnTranslate.disabled = false;
        }
    }

    // Event listeners
    btnTranslate.addEventListener("click", () => generateSigns(textInput.value));

    textInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
            generateSigns(textInput.value);
        }
    });

    presetBtns.forEach(btn => {
        btn.addEventListener("click", () => {
            const val = btn.getAttribute("data-text");
            textInput.value = val;
            generateSigns(val);
        });
    });

    // Initial load
    if (textInput.value) {
        generateSigns(textInput.value);
    }
});
