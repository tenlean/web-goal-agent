// Shared layout for the Brewkit docs: the sidebar and the search index.
const PAGES = [
  { title: "Introduction", url: "index.html", text: "Brewkit controls smart kettles from Python and the command line." },
  { title: "Getting started", url: "getting-started.html", text: "Install Brewkit with pip and connect to your kettle." },
  { title: "Configuration", url: "configuration.html", text: "Options in brewkit.toml: brew_temp, steep_time, max_cups, auto_clean." },
  { title: "CLI reference", url: "cli.html", text: "Commands: brewkit brew, brewkit status, brewkit doctor." },
  { title: "API: Client", url: "api-client.html", text: "Client.connect, Client.brew, Client.status." },
  { title: "API: Timer", url: "api-timer.html", text: "Timer.start, Timer.pause, Timer.reset." },
  { title: "Changelog", url: "changelog.html", text: "Release notes for every Brewkit version." },
  { title: "Troubleshooting", url: "troubleshooting.html", text: "Fixes for a missing kettle, a silent timer and brewing that stops." },
  { title: "Roadmap", url: "roadmap.html", text: "Plans for Brewkit 3.0." },
  { title: "Download", url: "download.html", text: "Download the Brewkit installer." },
];

function renderLayout() {
  const links = PAGES.map((page) => `<li><a href="${page.url}">${page.title}</a></li>`).join("");
  document.getElementById("sidebar").innerHTML = `
    <form action="search.html" method="get" role="search">
      <label>Search the docs <input type="search" name="q"></label>
      <button type="submit">Search</button>
    </form>
    <nav aria-label="Documentation"><ul>${links}</ul></nav>`;
}
