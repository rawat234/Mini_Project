const express = require("express");

const { predictNews } = require("../controllers/predictController");

const router = express.Router();

router.post("/", predictNews);

module.exports = router;
