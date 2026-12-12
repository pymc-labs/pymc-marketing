// GA4 measurement for the PyMC-Marketing docs.
//
// layout.html owns the GA4 bootstrap (gtag definition, consent mode,
// default event parameters, gtag.js and config). It defines window.gtag
// only when measurement is enabled (RTD PR previews load no GA at all),
// so this file bails out early without gtag and never shows the consent
// banner on builds without a stream.
//
// Docs search is NOT instrumented here: the theme ships with
// search_as_you_type disabled, so searches land on search.html?q=...,
// which GA4's enhanced-measurement site search tracks natively with the
// search_term parameter (keep that toggle ON in the GA4 Admin; DO turn
// OFF its outbound-clicks toggle, replaced by outbound_click/cta_click).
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
//   buttons on the homepage (.pm-cta-button). cta_id is derived from the
//   link target, not the label, so translations report the same ids.

(function () {
  "use strict";

  // The measurement ID lives only in conf.py and layout.html; this file
  // never configures the tag itself, it only sends events through gtag.
  if (typeof window.gtag !== "function") {
    return;
  }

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
      // Everything in these docs is Python, so the code block language
      // would just be noise. The page the copy happened on is the useful
      // part.
      send("copy_code", { copy_source: "button" });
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
        send("copy_code", { copy_source: "manual" });
      }
    },
    true
  );

  // --- docs search tracking ---------------------------------------------
  // The pydata theme searches as-you-type via Search.performSearch
  // (searchtools.js; the 300ms debounce lives in pydata's
  // pydata-sphinx-theme.js), so users rarely navigate to search.html?q=...
  // --- outbound link tracking ------------------------------------------
  document.addEventListener(
    "click",
    function (ev) {
      var link = ev.target.closest && ev.target.closest("a[href]");
      if (!link) {
        return;
      }
      var href = link.getAttribute("href");
      // Protocol-agnostic: resolve against the current URL and decide by
      // host, not by scheme. mailto:, tel:, javascript: have no host and
      // are skipped.
      var target;
      try {
        target = new URL(href, window.location.href);
      } catch (err) {
        return;
      }
      if (!target.hostname) {
        return;
      }
      // CTAs are tracked no matter where they point: some lead off-site
      // (contact, Calendly) and some to an internal page (RFP brief).
      var cta = link.closest(".pm-cta-button, .pm-navbar-contact");
      if (cta) {
        send("cta_click", {
          cta_location: cta.classList.contains("pm-navbar-contact")
            ? "navbar"
            : "body",
          // Derived from the target, not the label, so translated builds
          // report the same ids for the same button.
          cta_id: (target.hostname + target.pathname)
            .toLowerCase()
            .replace(/[^a-z0-9]+/g, "_")
            .replace(/^_+|_+$/g, "")
            .slice(0, 40),
          link_url: href,
          link_text: (link.textContent || "").trim().slice(0, 80),
        });
      } else {
        // Plain external links only; internal navigation is page views.
        // (The non-CTA target was already resolved above.)
        var sameHost =
          target.hostname.replace(/^www\./, "") ===
          window.location.hostname.replace(/^www\./, "");
        if (sameHost) {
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

  // --- consent ---------------------------------------------------------
  // layout.html queues consent default (denied) before this script runs,
  // and ships no UI to grant it, so without this the docs would only ever
  // send cookieless pings. Ask once, remember the choice, and tell GA4.
  // Ad-related consent stays denied in every path, so granting analytics
  // never enables ad tracking.
  var CONSENT_KEY = "pmm_docs_ga_consent";

  function consentGranted() {
    try {
      return localStorage.getItem(CONSENT_KEY) === "granted";
    } catch (err) {
      return false;
    }
  }

  function consentDenied() {
    try {
      return localStorage.getItem(CONSENT_KEY) === "denied";
    } catch (err) {
      return true;
    }
  }

  function setConsent(granted) {
    window.gtag("consent", "update", {
      ad_storage: "denied",
      ad_user_data: "denied",
      ad_personalization: "denied",
      analytics_storage: granted ? "granted" : "denied",
    });
  }

  function showConsentBanner() {
    // Palette and wording follow the docs theme (see custom.css):
    // surface/ink/border variables adapt to light and dark mode, and the
    // accept button uses the lime accent the CTA buttons use.
    var bar = document.createElement("div");
    bar.setAttribute("role", "dialog");
    bar.setAttribute("aria-label", "Analytics consent");
    bar.style.cssText =
      "position:fixed;left:16px;right:16px;bottom:16px;z-index:9999;" +
      "max-width:520px;margin:0 auto;padding:16px 20px;" +
      "background:var(--pm-surface,#edf4f5);color:var(--pm-ink,#102f43);" +
      "border:1px solid var(--pm-border,#cbdadf);border-radius:8px;" +
      "font-size:14px;line-height:1.5;box-shadow:0 4px 16px rgba(0,0,0,.25);";
    bar.innerHTML =
      '<p style="margin:0 0 12px;">We use Google Analytics cookies to see ' +
      "which docs pages are useful and where people get stuck. No ad " +
      "tracking; the data is not used for advertising. You can change " +
      "your choice anytime.</p>";
    var row = document.createElement("div");
    row.style.cssText = "display:flex;gap:8px;justify-content:flex-end;";
    var decline = document.createElement("button");
    decline.textContent = "Decline";
    decline.style.cssText = "padding:6px 14px;border-radius:6px;" +
      "border:1px solid var(--pm-muted,#526570);background:transparent;" +
      "color:var(--pm-ink,#102f43);cursor:pointer;";
    var accept = document.createElement("button");
    accept.textContent = "Accept";
    accept.style.cssText = "padding:6px 14px;border-radius:6px;" +
      "border:1px solid #a9e34b;background:#a9e34b;color:#102c1d;" +
      "cursor:pointer;font-weight:600;";
    decline.addEventListener("click", function () {
      try {
        localStorage.setItem(CONSENT_KEY, "denied");
      } catch (err) {
        // no-op: consent stays denied for this visit
      }
      // Downgrade immediately, not just on the next navigation: the
      // Cookie settings link can reach this handler on a page that was
      // already granted.
      setConsent(false);
      bar.remove();
    });
    accept.addEventListener("click", function () {
      try {
        localStorage.setItem(CONSENT_KEY, "granted");
      } catch (err) {
        // no-op: consent stays denied for this visit
      }
      setConsent(true);
      bar.remove();
    });
    row.appendChild(decline);
    row.appendChild(accept);
    bar.appendChild(row);
    document.body.appendChild(bar);
  }

  // The banner says the choice can be changed anytime, so once a choice
  // is stored, expose a small revisit link in the footer.
  function addCookieSettingsLink() {
    var slot =
      document.querySelector("footer.bd-footer-content") ||
      document.querySelector("footer .bd-footer-content");
    if (!slot || slot.querySelector(".pm-cookie-settings")) {
      return;
    }
    var link = document.createElement("a");
    link.href = "#";
    link.className = "pm-cookie-settings";
    link.textContent = "Cookie settings";
    link.style.cssText =
      "font-size:12px;opacity:.7;color:var(--pm-muted,#526570);";
    link.addEventListener("click", function (ev) {
      ev.preventDefault();
      try {
        localStorage.removeItem(CONSENT_KEY);
      } catch (err) {
        // no-op: banner will still show for this visit
      }
      showConsentBanner();
    });
    slot.appendChild(link);
  }

  if (consentGranted() || consentDenied()) {
    if (consentGranted()) {
      setConsent(true);
    }
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", addCookieSettingsLink);
    } else {
      addCookieSettingsLink();
    }
  } else if (navigator.doNotTrack !== "1") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", showConsentBanner);
    } else {
      showConsentBanner();
    }
  }
})();
