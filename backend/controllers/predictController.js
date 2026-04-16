const path = require("path");
const { spawn } = require("child_process");

const PYTHON_COMMAND = process.env.PYTHON_COMMAND || "python";
const predictScript = path.join(__dirname, "..", "..", "ml-model", "predict.py");

const extractJsonPayload = (rawOutput) => {
  const trimmed = rawOutput.trim();
  const firstBrace = trimmed.indexOf("{");
  const lastBrace = trimmed.lastIndexOf("}");

  if (firstBrace === -1 || lastBrace === -1 || firstBrace > lastBrace) {
    throw new Error("Python script did not return valid JSON.");
  }

  return trimmed.slice(firstBrace, lastBrace + 1);
};

const predictNews = (req, res) => {
  const { text } = req.body;
  let responseSent = false;

  if (!text || !text.trim()) {
    return res.status(400).json({
      error: "News text is required."
    });
  }

  const pythonProcess = spawn(PYTHON_COMMAND, [predictScript, text], {
    cwd: path.join(__dirname, "..", "..")
  });

  let stdout = "";
  let stderr = "";

  pythonProcess.stdout.on("data", (chunk) => {
    stdout += chunk.toString();
  });

  pythonProcess.stderr.on("data", (chunk) => {
    stderr += chunk.toString();
  });

  pythonProcess.on("error", (error) => {
    if (responseSent) {
      return;
    }

    responseSent = true;
    console.error("Failed to start Python process:", error);
    res.status(500).json({
      error: "Unable to start prediction service.",
      details: error.message
    });
  });

  pythonProcess.on("close", (code) => {
    if (responseSent) {
      return;
    }

    if (code !== 0) {
      responseSent = true;
      console.error("Python prediction failed:", stderr);
      return res.status(500).json({
        error: "Prediction service failed.",
        details: stderr.trim() || "Unknown Python error"
      });
    }

    try {
      const jsonPayload = extractJsonPayload(stdout);
      const prediction = JSON.parse(jsonPayload);
      responseSent = true;
      return res.json(prediction);
    } catch (error) {
      responseSent = true;
      console.error("Failed to parse Python response:", error, stdout);
      return res.status(500).json({
        error: "Invalid prediction response.",
        details: error.message
      });
    }
  });
};

module.exports = {
  predictNews
};
