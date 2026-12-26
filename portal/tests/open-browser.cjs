// With an explicit endpoint, keep supporting dedicated Browser View sessions.
// The automated release suite launches a separate Chromium for each test file.
module.exports = function openBrowser() {
  const {chromium} = require(process.argv[2] || 'playwright');
  return process.argv[3] ? chromium.connectOverCDP(process.argv[3]) : chromium.launch();
};
