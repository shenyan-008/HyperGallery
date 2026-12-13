/**
 * AISmart Gallery locale state and static UI resource binding.
 */
(function () {
    'use strict';

    const RESOURCE_VERSION = '29';  // 改 static/config/ui_i18n.json 时递增，避免浏览器用旧词典
    const storageKey = 'aismart-locale';
    const allowedLocales = new Set(['zh', 'en']);
    let locale = allowedLocales.has(localStorage.getItem(storageKey))
        ? localStorage.getItem(storageKey)
        : 'zh';
    let strings = {};
    let resolveReady;
    const ready = new Promise((resolve) => {
        resolveReady = resolve;
    });

    function t(key, fallback = key) {
        const entry = strings[key];
        return entry && entry[locale] ? entry[locale] : fallback;
    }

    function format(key, params = {}, fallback = key) {
        return t(key, fallback).replace(/\{([a-zA-Z0-9_]+)\}/g, (match, name) => {
            return Object.prototype.hasOwnProperty.call(params, name)
                ? String(params[name])
                : match;
        });
    }

    function elements(root, selector) {
        const matches = [];
        if (root instanceof Element && root.matches(selector)) {
            matches.push(root);
        }
        return matches.concat(Array.from(root.querySelectorAll(selector)));
    }

    function apply(root = document) {
        elements(root, '[data-i18n]').forEach((element) => {
            element.textContent = t(element.dataset.i18n, element.textContent);
        });
        elements(root, '[data-i18n-title]').forEach((element) => {
            element.title = t(element.dataset.i18nTitle, element.title);
        });
        elements(root, '[data-i18n-placeholder]').forEach((element) => {
            element.placeholder = t(element.dataset.i18nPlaceholder, element.placeholder);
        });
        elements(root, '[data-i18n-aria-label]').forEach((element) => {
            element.setAttribute(
                'aria-label',
                t(element.dataset.i18nAriaLabel, element.getAttribute('aria-label') || ''),
            );
        });
        elements(root, '[data-i18n-alt]').forEach((element) => {
            element.alt = t(element.dataset.i18nAlt, element.alt);
        });
        document.documentElement.lang = locale === 'zh' ? 'zh-CN' : 'en';
        document.querySelectorAll('[data-locale]').forEach((button) => {
            const active = button.dataset.locale === locale;
            button.classList.toggle('active', active);
            button.setAttribute('aria-pressed', String(active));
        });
        document.querySelectorAll('[data-locale-toggle]').forEach((button) => {
            button.textContent = locale === 'zh' ? '中' : 'EN';
            const tip = locale === 'zh' ? '切换为英文 (Switch to English)' : 'Switch to Chinese (切换为中文)';
            button.title = tip;
            button.setAttribute('aria-label', tip);
        });
    }

    function setLocale(nextLocale) {
        if (!allowedLocales.has(nextLocale)) return false;
        locale = nextLocale;
        localStorage.setItem(storageKey, locale);
        apply();
        window.dispatchEvent(new CustomEvent('gallery:locale-changed', {
            detail: { locale },
        }));
        return true;
    }

    async function init() {
        try {
            // 必须带版本参数：无 Cache-Control 时浏览器会按启发式缓存这个 JSON，
            // 新加的文案键取不到就会回退成元素原文本（缺兜底时表现为空白按钮）。
            // 改 ui_i18n.json 后请递增 RESOURCE_VERSION。
            const response = await fetch(
                `/static/config/ui_i18n.json?v=${RESOURCE_VERSION}`
            );
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const resource = await response.json();
            strings = resource.strings || {};
        } catch (error) {
            console.error('Failed to load UI locale resource:', error);
        }
        document.querySelectorAll('[data-locale]').forEach((button) => {
            button.addEventListener('click', () => setLocale(button.dataset.locale));
        });
        document.querySelectorAll('[data-locale-toggle]').forEach((button) => {
            button.addEventListener('click', () => setLocale(locale === 'zh' ? 'en' : 'zh'));
        });
        apply();
    }

    async function start() {
        try {
            await init();
        } catch (error) {
            console.error('Failed to initialize UI locale:', error);
        } finally {
            resolveReady();
        }
    }

    window.GalleryI18n = {
        getLocale: () => locale,
        setLocale,
        t,
        format,
        apply,
        ready,
    };

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', start, { once: true });
    } else {
        start();
    }
})();
