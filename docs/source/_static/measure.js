// GA4 measurement for the PyMC-Marketing docs.
//
// The theme loads gtag.js and calls gtag('config', ...) itself (see
// html_theme_options["analytics"] in conf.py). This file only adds events
// on top of that. Content groups are set per page in layout.html via
// gtag('set', 'content_group', ...), which must run before gtag.js loads.
//
// Events added here:
// - copy_code: user clicks a copy button (sphinx_copybutton) or copies
//   text from a highlighted code block. In docs, copying the install
//   snippet is the closest analog to add-to-cart.
// - outbound_click: user follows an external link (GitHub, PyPI,
//   Discord, forum). These exits are the docs' conversion events.
// - cta_click: user follows a call-to-action link. Same exit as
//   outbound_click but reported separately so the persistent navbar
//   "Contact us" button (.pm-navbar-contact) does not swamp the CTA
//   buttons on the homepage (.pm-cta-button). doc_language and
//   doc_version default parameters are set in layout.html.

(function () {
  "use strict";

  var GA_MEASUREMENT_ID = "G-DNPNG22HVY";

  function send(event, params) {
    if (typeof window.gtag === "function") {
      window.gtag("event", event, params);
    }
  }

  // --- copy tracking ---------------------------------------------------
  // sphinx_copybutton replaces the built-in copy behavior, so listen for
  // clicks on its buttons and for plain copy events inside code blocks.
  document.addEventListener(
    "click",
    function (ev) {
      var btn = ev.target.closest && ev.target.closest(".copybtn");
      if (!btn) {
        return;
      }
      var block = btn.closest(".highlight") || btn.parentElement;
      var lang = "";
      var highlight = block && block.className.match(/highlight-([a-z0-9_-]+)/);
      if (highlight) {
        lang = highlight[1];
      }
      send("copy_code", {
        code_language: lang,
        page_path: window.location.pathname,
      });
    },
    true
  );

  document.addEventListener(
    "copy",
    function () {
      var sel = window.getSelection();
      if (!sel || sel.rangeCount === 0) {
        return;
      }
      var node = sel.getRangeAt(0).commonAncestorContainer;
      if (node.nodeType === Node.TEXT_NODE) {
        node = node.parentElement;
      }
      if (node && node.closest && node.closest(".highlight")) {
        send("copy_code", {
          code_language: "manual",
          page_path: window.location.pathname,
        });
      }
    },
    true
  );

  // --- outbound link tracking ------------------------------------------
  document.addEventListener(
    "click",
    function (ev) {
      var link = ev.target.closest && ev.target.closest("a[href]");
      if (!link) {
        return;
      }
      var href = link.getAttribute("href");
      if (!href) {
        return;
      }
      // CTAs are tracked no matter where they point: some lead off-site
      // (contact, Calendly) and some to an internal page (RFP brief).
      var cta = link.closest(".pm-cta-button, .pm-navbar-contact");
      if (cta) {
        send("cta_click", {
          page_path: window.location.pathname,
          cta_location: cta.classList.contains("pm-navbar-contact")
            ? "navbar"
            : "body",
          cta_id: (link.textContent || "")
            .trim()
            .toLowerCase()
            .replace(/\s+/g, "_")
            .slice(0, 40),
          link_url: href,
          link_text: (link.textContent || "").trim().slice(0, 80),
        });
      } else {
        // Plain external links only; internal navigation is page views.
        if (href.indexOf("http") !== 0) {
          return;
        }
        var target;
        try {
          target = new URL(href);
        } catch (err) {
          return;
        }
        if (target.hostname === window.location.hostname) {
          return;
        }
        send("outbound_click", {
          link_url: href,
          link_text: (link.textContent || "").trim().slice(0, 80),
        });
      }
    },
    true
  );

  // Safety net: if the theme has not initialized gtag by the time events
  // fire, queue them so the measurement ID still gets configured.
  window.dataLayer = window.dataLayer || [];
  if (typeof window.gtag !== "function") {
    window.gtag = function () {
      window.dataLayer.push(arguments);
    };
    window.gtag("js", new Date());
    window.gtag("config", GA_MEASUREMENT_ID, { send_page_view: false });
  }
})();
