const form = document.getElementById("news-form");
const textarea = document.getElementById("news-text");
const submitButton = document.getElementById("submit-btn");
const sampleButton = document.getElementById("sample-btn");
const resultCard = document.getElementById("result-card");
const predictionText = document.getElementById("prediction-text");
const confidenceText = document.getElementById("confidence-text");
const statusText = document.getElementById("status-text");

const sampleText =
  "Government officials confirmed that the city has approved a new public transport project after a vote in the council meeting on Monday evening.";

const renderResult = ({ prediction, confidence, message }) => {
  resultCard.classList.remove("hidden", "result-real", "result-fake");

  if (prediction === "Real") {
    resultCard.classList.add("result-real");
  } else if (prediction === "Fake") {
    resultCard.classList.add("result-fake");
  }

  predictionText.textContent = prediction || "Unknown";
  confidenceText.textContent = confidence ? `Confidence: ${confidence}` : "";
  statusText.textContent = message || "";
};

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const text = textarea.value.trim();
  if (!text) {
    renderResult({
      prediction: "Input Required",
      confidence: "",
      message: "Please enter some news text before running the detector."
    });
    return;
  }

  submitButton.disabled = true;
  submitButton.textContent = "Analyzing...";
  renderResult({
    prediction: "Analyzing...",
    confidence: "",
    message: "The model is processing your text."
  });

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ text })
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.details || data.error || "Prediction request failed.");
    }

    renderResult({
      prediction: data.prediction,
      confidence: data.confidence,
      message:
        data.prediction === "Fake"
          ? "The model found language patterns commonly associated with misleading content."
          : "The model found language patterns more similar to reliable reporting."
    });
  } catch (error) {
    renderResult({
      prediction: "Error",
      confidence: "",
      message: error.message || "Something went wrong while contacting the server."
    });
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "Check News";
  }
});

sampleButton.addEventListener("click", () => {
  textarea.value = sampleText;
  textarea.focus();
});
