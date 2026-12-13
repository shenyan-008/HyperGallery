/**
 * LiquidSelect — 将浏览器原生 <select> 渐进增强为 macOS Liquid Glass 液态玻璃下拉菜单。
 *
 * 设计约束：
 * - 原 <select> 保留在 DOM 原位（视觉隐藏），所有既有 id / value / options / change 监听 100% 兼容。
 * - 弹出菜单挂在 document.body 顶层，避免任何父级 overflow 或 Backdrop Root 截断毛玻璃效果。
 * - 通过 MutationObserver 与实例 value/selectedIndex 代理自动同步 i18n 文本更新与脚本改值。
 */
(function () {
    'use strict';

    if (typeof window === 'undefined' || typeof document === 'undefined') return;

    const CARET_SVG = '<svg class="liquid-select-caret" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M2.5 4.25L6 7.75L9.5 4.25" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>';

    let activeState = null;

    function closeActive(restoreFocus = false) {
        if (!activeState) return;
        const { trigger, menu } = activeState;
        menu.classList.remove('open');
        trigger.setAttribute('aria-expanded', 'false');
        activeState = null;
        if (restoreFocus && trigger.isConnected) {
            trigger.focus({ preventScroll: true });
        }
    }

    function positionMenu(trigger, menu) {
        const rect = trigger.getBoundingClientRect();
        const margin = 8;
        const gap = 6;
        menu.style.minWidth = `${Math.max(132, Math.round(rect.width))}px`;
        menu.style.left = '0px';
        menu.style.top = '0px';
        menu.classList.add('open');

        const menuRect = menu.getBoundingClientRect();
        let left = rect.left;
        if (left + menuRect.width > window.innerWidth - margin) {
            left = Math.max(margin, window.innerWidth - margin - menuRect.width);
        }
        if (left < margin) left = margin;

        const spaceBelow = window.innerHeight - rect.bottom - margin;
        const spaceAbove = rect.top - margin;
        let top;
        if (spaceBelow >= menuRect.height + gap || spaceBelow >= spaceAbove) {
            top = Math.min(window.innerHeight - margin - menuRect.height, rect.bottom + gap);
        } else {
            top = Math.max(margin, rect.top - menuRect.height - gap);
        }

        menu.style.left = `${Math.round(left)}px`;
        menu.style.top = `${Math.round(top)}px`;
    }

    function syncTriggerDisplay(select, trigger, labelEl) {
        const opt = select.options[select.selectedIndex] || select.options[0];
        labelEl.textContent = opt ? opt.textContent : '';
        trigger.disabled = !!select.disabled;
        trigger.hidden = !!select.hidden;
        if (select.title) trigger.title = select.title;
        if (select.getAttribute('aria-label')) {
            trigger.setAttribute('aria-label', select.getAttribute('aria-label'));
        }
    }

    function renderMenuOptions(select, menu, trigger, labelEl) {
        menu.innerHTML = '';
        const options = Array.from(select.options);
        options.forEach((opt, idx) => {
            if (opt.hidden) return;
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'liquid-select-option';
            btn.setAttribute('role', 'option');
            btn.dataset.index = String(idx);
            btn.textContent = opt.textContent;
            btn.disabled = !!opt.disabled;
            if (idx === select.selectedIndex) {
                btn.classList.add('is-selected');
                btn.setAttribute('aria-selected', 'true');
            } else {
                btn.setAttribute('aria-selected', 'false');
            }
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                if (opt.disabled) return;
                const changed = select.selectedIndex !== idx;
                select.selectedIndex = idx;
                syncTriggerDisplay(select, trigger, labelEl);
                closeActive(true);
                if (changed) {
                    select.dispatchEvent(new Event('change', { bubbles: true }));
                }
            });
            menu.appendChild(btn);
        });
    }

    function enhanceSelect(select) {
        if (!select || select.tagName !== 'SELECT') return;
        if (select.dataset.liquidSelectEnhanced === '1') return;
        if (select.multiple || select.size > 1) return;
        if (select.dataset.nativeSelect === 'true') return;
        select.dataset.liquidSelectEnhanced = '1';

        const trigger = document.createElement('button');
        trigger.type = 'button';
        trigger.className = 'liquid-select-trigger';
        if (select.classList.contains('llm-control') || select.closest('.build-controls-grid') || select.closest('.compute-panel')) {
            trigger.classList.add('is-block');
        }
        trigger.setAttribute('aria-haspopup', 'listbox');
        trigger.setAttribute('aria-expanded', 'false');
        trigger.dataset.forSelect = select.id || '';

        const labelEl = document.createElement('span');
        labelEl.className = 'liquid-select-label';
        trigger.appendChild(labelEl);
        trigger.insertAdjacentHTML('beforeend', CARET_SVG);

        const menu = document.createElement('div');
        menu.className = 'liquid-select-menu';
        menu.setAttribute('role', 'listbox');
        document.body.appendChild(menu);

        select.classList.add('liquid-select-native');
        select.tabIndex = -1;
        select.insertAdjacentElement('afterend', trigger);

        syncTriggerDisplay(select, trigger, labelEl);

        // 拦截编程式 select.value / select.selectedIndex 赋值，保证触发按钮实时同步
        const proto = HTMLSelectElement.prototype;
        const valDesc = Object.getOwnPropertyDescriptor(proto, 'value');
        const idxDesc = Object.getOwnPropertyDescriptor(proto, 'selectedIndex');
        if (valDesc && valDesc.get && valDesc.set) {
            try {
                Object.defineProperty(select, 'value', {
                    configurable: true,
                    get() { return valDesc.get.call(this); },
                    set(v) {
                        valDesc.set.call(this, v);
                        syncTriggerDisplay(select, trigger, labelEl);
                    },
                });
            } catch (_) { }
        }
        if (idxDesc && idxDesc.get && idxDesc.set) {
            try {
                Object.defineProperty(select, 'selectedIndex', {
                    configurable: true,
                    get() { return idxDesc.get.call(this); },
                    set(v) {
                        idxDesc.set.call(this, v);
                        syncTriggerDisplay(select, trigger, labelEl);
                    },
                });
            } catch (_) { }
        }

        select.addEventListener('change', () => {
            syncTriggerDisplay(select, trigger, labelEl);
        });

        const openMenu = () => {
            if (select.disabled) return;
            if (activeState && activeState.select === select) {
                closeActive(false);
                return;
            }
            closeActive(false);
            renderMenuOptions(select, menu, trigger, labelEl);
            positionMenu(trigger, menu);
            trigger.setAttribute('aria-expanded', 'true');
            activeState = { select, trigger, menu, labelEl };
            const selectedBtn = menu.querySelector('.liquid-select-option.is-selected');
            if (selectedBtn && typeof selectedBtn.scrollIntoView === 'function') {
                selectedBtn.scrollIntoView({ block: 'nearest' });
            }
        };

        trigger.addEventListener('click', (e) => {
            e.stopPropagation();
            openMenu();
        });

        trigger.addEventListener('keydown', (e) => {
            if (e.key === 'ArrowDown' || e.key === 'ArrowUp' || e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                if (!activeState || activeState.select !== select) {
                    openMenu();
                } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                    const items = Array.from(menu.querySelectorAll('.liquid-select-option:not(:disabled)'));
                    if (!items.length) return;
                    const cur = items.findIndex(el => el.classList.contains('is-focused') || el.classList.contains('is-selected'));
                    const next = e.key === 'ArrowDown'
                        ? (cur + 1) % items.length
                        : (cur - 1 + items.length) % items.length;
                    items.forEach(el => el.classList.remove('is-focused'));
                    items[next].classList.add('is-focused');
                    items[next].focus({ preventScroll: true });
                }
            } else if (e.key === 'Escape') {
                closeActive(true);
            }
        });

        menu.addEventListener('keydown', (e) => {
            const items = Array.from(menu.querySelectorAll('.liquid-select-option:not(:disabled)'));
            if (!items.length) return;
            const cur = items.indexOf(document.activeElement);
            if (e.key === 'ArrowDown') {
                e.preventDefault();
                const next = items[(cur + 1) % items.length];
                next.focus({ preventScroll: true });
            } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                const prev = items[(cur - 1 + items.length) % items.length];
                prev.focus({ preventScroll: true });
            } else if (e.key === 'Escape') {
                e.preventDefault();
                closeActive(true);
            }
        });

        // 监听 option 变动、i18n 文本切换与 disabled/hidden 变化
        const mo = new MutationObserver(() => {
            syncTriggerDisplay(select, trigger, labelEl);
            if (activeState && activeState.select === select) {
                renderMenuOptions(select, menu, trigger, labelEl);
                positionMenu(trigger, menu);
            }
        });
        mo.observe(select, {
            childList: true,
            subtree: true,
            characterData: true,
            attributes: true,
            attributeFilter: ['disabled', 'hidden', 'title', 'aria-label'],
        });
    }

    function enhanceAll(root = document) {
        if (!root || typeof root.querySelectorAll !== 'function') return;
        root.querySelectorAll('select').forEach(enhanceSelect);
    }

    function init() {
        enhanceAll(document);

        document.addEventListener('click', (e) => {
            if (!activeState) return;
            if (activeState.menu.contains(e.target) || activeState.trigger.contains(e.target)) return;
            closeActive(false);
        });

        window.addEventListener('resize', () => closeActive(false), { passive: true });
        window.addEventListener('scroll', (e) => {
            if (!activeState) return;
            if (activeState.menu.contains(e.target)) return;
            closeActive(false);
        }, true);

        const bodyObserver = new MutationObserver((mutations) => {
            for (const m of mutations) {
                for (const node of m.addedNodes) {
                    if (!node || node.nodeType !== 1) continue;
                    if (node.tagName === 'SELECT') enhanceSelect(node);
                    else if (typeof node.querySelectorAll === 'function') {
                        node.querySelectorAll('select').forEach(enhanceSelect);
                    }
                }
            }
        });
        if (document.body) {
            bodyObserver.observe(document.body, { childList: true, subtree: true });
        }
    }

    window.LiquidSelect = { enhance: enhanceSelect, enhanceAll, close: closeActive };

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
