// Settings kept between runs, in the user's app-data folder.
"use strict";
const fs = require("fs");
const path = require("path");
const { normalizeSettings } = require("./layout");

function load(dir) {
  try { return normalizeSettings(JSON.parse(fs.readFileSync(path.join(dir, "settings.json"), "utf8"))); }
  catch { return normalizeSettings(null); }
}

function save(dir, settings) {
  try {
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, "settings.json"), JSON.stringify(settings, null, 2));
  } catch { /* a read-only profile must not stop the captions */ }
}

module.exports = { load, save };
