/**
 * AISmart Gallery - 顶栏固定登录门户入口与账号安全设置弹窗
 * 参考 Immich / PhotoPrism / Alist 交互：
 * - 顶栏右侧常驻显示当前保护状态，不随工具栏横向滚动被遮挡
 * - 网页内直接开启/关闭登录保护、修改密码、配公网直连 IP、吊销全设备会话（免改 .env 免重启）
 */

const AuthPortal = {
    _state: {
        enabled: false,
        username: 'admin',
        has_password: false,
        session_ttl_hours: 168,
        allow_public_ip: false,
        env_locked: false,
        env_locked_fields: [],
        login_url: '/login',
        authenticated: true,
        current_user: null,
        role: 'admin',
        display_name: null,
        guest_count: 0,
    },
    _activeTab: 'admin',
    _guests: [],
    _editingGuestId: null,
    _selectedFolders: [],
    _selectedTags: [],
    _tagCatalogItems: [],
    _tagLabelByKey: new Map(),
    _folderBrowserLoaded: false,
    _tagCatalogLoaded: false,
    _initialized: false,
    _saving: false,
    _guestSaving: false,

    _isGuestSession() {
        if (this._state && this._state.role === 'guest') return true;
        return Boolean(typeof window !== 'undefined' && window.__CONFIG__ && window.__CONFIG__.AUTH_ROLE === 'guest');
    },

    _t(key, fallback) {
        if (typeof GalleryI18n !== 'undefined' && typeof GalleryI18n.t === 'function') {
            return GalleryI18n.t(key, fallback || key);
        }
        return fallback || key;
    },

    _fmt(key, params, fallback) {
        if (typeof GalleryI18n !== 'undefined' && typeof GalleryI18n.format === 'function') {
            return GalleryI18n.format(key, params, fallback || key);
        }
        return fallback || key;
    },

    _el(id) {
        return typeof document !== 'undefined' ? document.getElementById(id) : null;
    },

    _scorePassword(pw) {
        if (!pw) return { level: '', key: '' };
        let score = 0;
        if (pw.length >= 6) score += 1;
        if (pw.length >= 10) score += 1;
        if (/[a-z]/.test(pw) && /[A-Z]/.test(pw)) score += 1;
        if (/\d/.test(pw)) score += 1;
        if (/[^A-Za-z0-9]/.test(pw)) score += 1;
        if (pw.length < 8 || score <= 2) return { level: 'weak', key: 'auth.strength_weak' };
        if (score <= 3) return { level: 'medium', key: 'auth.strength_medium' };
        return { level: 'strong', key: 'auth.strength_strong' };
    },

    _portalAbsoluteUrl() {
        const origin = (typeof window !== 'undefined' && window.location && window.location.origin)
            ? window.location.origin
            : '';
        return `${origin}/login`;
    },

    _renderTopBar() {
        const btn = this._el('btn-auth-portal');
        const dot = this._el('auth-portal-dot');
        const label = this._el('auth-portal-label');
        const logoutBtn = this._el('btn-logout');
        const isGuest = this._isGuestSession();
        const enabled = isGuest ? true : Boolean(this._state.enabled);

        if (typeof window !== 'undefined') {
            window.__CONFIG__ = window.__CONFIG__ || {};
            window.__CONFIG__.AUTH_ENABLED = enabled;
        }
        if (btn) {
            btn.classList.toggle('is-protected', enabled && !isGuest);
            btn.classList.toggle('is-guest', isGuest);
            if (isGuest) {
                btn.title = this._t('auth.guest_role_badge', '访客 · 只读');
            }
        }
        if (dot) {
            dot.classList.toggle('is-protected', enabled && !isGuest);
            dot.classList.toggle('is-guest', isGuest);
        }
        if (label) {
            if (isGuest) {
                const cfg = (typeof window !== 'undefined' && window.__CONFIG__) || {};
                const who = cfg.AUTH_DISPLAY_NAME || cfg.AUTH_USER || this._state.display_name || this._state.current_user || '';
                const badge = this._t('auth.guest_role_badge', '访客 · 只读');
                label.textContent = who ? `${who} · ${badge}` : badge;
            } else {
                label.textContent = enabled
                    ? (this._state.current_user || this._state.username || this._t('auth.portal_btn_open'))
                    : this._t('auth.portal_btn_open');
            }
        }
        if (logoutBtn) {
            logoutBtn.hidden = !enabled;
            if (enabled && !logoutBtn.dataset.authBound && typeof AuthGuard !== 'undefined') {
                logoutBtn.dataset.authBound = '1';
                logoutBtn.addEventListener('click', () => {
                    void AuthGuard.logout();
                });
            }
        }
        const badgeEl = this._el('auth-guest-count-badge');
        if (badgeEl && !isGuest) {
            badgeEl.textContent = String(Number(this._state.guest_count || this._guests.length || 0));
        }
    },

    _setFeedback(kind, message) {
        const box = this._el('auth-settings-feedback');
        if (!box) return;
        if (!message) {
            box.hidden = true;
            box.textContent = '';
            box.className = 'auth-feedback';
            return;
        }
        box.hidden = false;
        box.textContent = message;
        box.className = `auth-feedback ${kind === 'error' ? 'is-error' : 'is-success'}`;
    },

    _syncFormAvailability() {
        const locked = Boolean(this._state.env_locked);
        const enabledEl = this._el('auth-set-enabled');
        const userEl = this._el('auth-set-username');
        const curPwWrap = this._el('auth-current-pw-field');
        const curPwEl = this._el('auth-set-current-password');
        const newPwEl = this._el('auth-set-new-password');
        const confirmPwEl = this._el('auth-set-confirm-password');
        const ttlEl = this._el('auth-set-ttl-hours');
        const pubEl = this._el('auth-set-allow-public-ip');
        const pubRow = this._el('auth-public-switch-row');
        const saveBtn = this._el('auth-set-save');
        const revokeBtn = this._el('auth-set-revoke-all');
        const lockNowBtn = this._el('auth-set-lock-now');

        const wantEnabled = Boolean(enabledEl && enabledEl.checked);
        const wasEnabledWithPw = Boolean(this._state.enabled && this._state.has_password);

        if (curPwWrap) {
            curPwWrap.hidden = !wasEnabledWithPw || locked;
        }
        if (newPwEl) {
            newPwEl.placeholder = this._state.has_password
                ? this._t('auth.new_password_placeholder')
                : this._t('auth.new_password_initial_placeholder');
        }
        if (pubEl) {
            if (!wantEnabled) {
                pubEl.checked = false;
            }
            pubEl.disabled = locked || !wantEnabled;
        }
        if (pubRow) {
            pubRow.classList.toggle('is-disabled', locked || !wantEnabled);
        }
        [enabledEl, userEl, curPwEl, newPwEl, confirmPwEl, ttlEl].forEach(el => {
            if (el) el.disabled = locked;
        });
        document.querySelectorAll('.auth-ttl-preset').forEach(btn => {
            btn.disabled = locked;
            const hrs = Number(btn.dataset.hours || 0);
            btn.classList.toggle('active', ttlEl && Number(ttlEl.value) === hrs);
        });
        if (saveBtn) {
            saveBtn.disabled = locked || this._saving;
        }
        if (revokeBtn) {
            revokeBtn.hidden = !this._state.enabled;
            revokeBtn.disabled = this._saving;
        }
        if (lockNowBtn) {
            lockNowBtn.hidden = !this._state.enabled;
        }
    },

    _renderStrength() {
        const newPwEl = this._el('auth-set-new-password');
        const wrap = this._el('auth-strength-wrap');
        const fill = this._el('auth-strength-fill');
        const text = this._el('auth-strength-text');
        if (!newPwEl || !wrap || !fill || !text) return;
        const val = newPwEl.value || '';
        if (!val) {
            wrap.hidden = true;
            fill.className = 'auth-strength-fill';
            text.textContent = '';
            return;
        }
        const info = this._scorePassword(val);
        wrap.hidden = false;
        fill.className = `auth-strength-fill ${info.level}`;
        text.textContent = this._t(info.key);
    },

    _renderModal() {
        const st = this._state;
        const card = this._el('auth-status-card');
        const dot = this._el('auth-modal-status-dot');
        const title = this._el('auth-modal-status-text');
        const meta = this._el('auth-modal-status-meta');
        const envBanner = this._el('auth-env-locked-banner');
        const urlCode = this._el('auth-portal-url-code');

        if (card) card.classList.toggle('is-protected', Boolean(st.enabled));
        if (dot) dot.classList.toggle('is-protected', Boolean(st.enabled));
        if (title) {
            title.textContent = st.enabled
                ? this._t('auth.status_protected')
                : this._t('auth.status_unprotected');
        }
        if (meta) {
            meta.textContent = st.enabled
                ? this._fmt('auth.status_user', { username: st.current_user || st.username })
                : '';
            meta.hidden = !st.enabled;
        }
        if (envBanner) {
            if (st.env_locked) {
                envBanner.hidden = false;
                envBanner.textContent = this._fmt('auth.status_env_locked', {
                    fields: (st.env_locked_fields || []).join(', '),
                });
            } else {
                envBanner.hidden = true;
                envBanner.textContent = '';
            }
        }
        if (urlCode) {
            urlCode.textContent = this._portalAbsoluteUrl();
        }

        const enabledEl = this._el('auth-set-enabled');
        const userEl = this._el('auth-set-username');
        const curPwEl = this._el('auth-set-current-password');
        const newPwEl = this._el('auth-set-new-password');
        const confirmPwEl = this._el('auth-set-confirm-password');
        const ttlEl = this._el('auth-set-ttl-hours');
        const pubEl = this._el('auth-set-allow-public-ip');

        if (enabledEl) enabledEl.checked = Boolean(st.enabled);
        if (userEl) userEl.value = st.username || 'admin';
        if (curPwEl) curPwEl.value = '';
        if (newPwEl) newPwEl.value = '';
        if (confirmPwEl) confirmPwEl.value = '';
        if (ttlEl) ttlEl.value = String(st.session_ttl_hours || 168);
        if (pubEl) pubEl.checked = Boolean(st.allow_public_ip);

        this._renderStrength();
        this._syncFormAvailability();
    },

    async refreshStatus() {
        if (this._isGuestSession()) {
            this._renderTopBar();
            return true;
        }
        try {
            const resp = await apiFetch('/api/auth/settings', { method: 'GET' });
            if (!resp || !resp.ok) return false;
            const data = await resp.json();
            if (data && typeof data === 'object') {
                this._state = Object.assign({}, this._state, data);
                this._renderTopBar();
                return true;
            }
        } catch (_err) {
            // 网络短暂抖动时保持上次状态
        }
        return false;
    },

    switchTab(tab) {
        this._activeTab = tab === 'guests' ? 'guests' : 'admin';
        const tabAdmin = this._el('auth-tab-admin');
        const tabGuests = this._el('auth-tab-guests');
        const panelAdmin = this._el('auth-panel-admin');
        const panelGuests = this._el('auth-panel-guests');
        if (tabAdmin) {
            tabAdmin.classList.toggle('active', this._activeTab === 'admin');
            tabAdmin.setAttribute('aria-selected', String(this._activeTab === 'admin'));
        }
        if (tabGuests) {
            tabGuests.classList.toggle('active', this._activeTab === 'guests');
            tabGuests.setAttribute('aria-selected', String(this._activeTab === 'guests'));
        }
        if (panelAdmin) panelAdmin.hidden = this._activeTab !== 'admin';
        if (panelGuests) panelGuests.hidden = this._activeTab !== 'guests';
        if (this._activeTab === 'guests') {
            this._showGuestListView();
            void this.loadGuests();
        }
    },

    async openModal() {
        if (this._isGuestSession()) return;
        const modal = this._el('auth-settings-modal');
        if (!modal) return;
        this._setFeedback('', '');
        this._setGuestListFeedback('', '');
        this._setGuestEditorFeedback('', '');
        modal.hidden = false;
        this.switchTab('admin');
        const ok = await this.refreshStatus();
        this._renderModal();
        if (!ok) {
            this._setFeedback('error', this._t('auth.err_load_failed'));
        }
    },

    closeModal() {
        const modal = this._el('auth-settings-modal');
        if (!modal) return;
        modal.hidden = true;
        this._setFeedback('', '');
    },

    isOpen() {
        const modal = this._el('auth-settings-modal');
        return Boolean(modal && !modal.hidden);
    },

    _mapErrorCode(code, detail) {
        const table = {
            invalid_username: 'auth.err_username_required',
            invalid_password: 'auth.err_password_too_short',
            password_required: 'auth.err_password_required',
            invalid_current_password: 'auth.err_invalid_current_password',
            env_locked: 'auth.err_env_locked',
            username_conflict: 'auth.guest_err_conflict',
        };
        if (code === 'invalid_policy') {
            return this._fmt('auth.guest_err_policy', { detail: detail || '' });
        }
        if (code && table[code]) {
            return this._t(table[code]);
        }
        return this._fmt('auth.err_request_failed', { detail: detail || '' });
    },

    async saveSettings(event) {
        if (event && typeof event.preventDefault === 'function') {
            event.preventDefault();
        }
        if (this._saving || this._state.env_locked) return;

        const enabled = Boolean(this._el('auth-set-enabled')?.checked);
        const username = (this._el('auth-set-username')?.value || '').trim();
        const currentPassword = this._el('auth-set-current-password')?.value || '';
        const newPassword = this._el('auth-set-new-password')?.value || '';
        const confirmPassword = this._el('auth-set-confirm-password')?.value || '';
        const ttlHours = parseInt(this._el('auth-set-ttl-hours')?.value || '168', 10) || 168;
        const allowPublicIp = Boolean(enabled && this._el('auth-set-allow-public-ip')?.checked);

        if (!username) {
            this._setFeedback('error', this._t('auth.err_username_required'));
            return;
        }
        if (newPassword && newPassword.length < 6) {
            this._setFeedback('error', this._t('auth.err_password_too_short'));
            return;
        }
        if (newPassword && newPassword !== confirmPassword) {
            this._setFeedback('error', this._t('auth.err_password_mismatch'));
            return;
        }
        if (enabled && !this._state.has_password && !newPassword) {
            this._setFeedback('error', this._t('auth.err_password_required'));
            return;
        }
        const sensitiveChange = Boolean(
            newPassword
            || username !== this._state.username
            || (this._state.enabled && !enabled)
            || (allowPublicIp && !this._state.allow_public_ip)
        );
        if (this._state.enabled && this._state.has_password && sensitiveChange && !currentPassword) {
            this._setFeedback('error', this._t('auth.err_current_password_required'));
            return;
        }

        this._saving = true;
        this._setFeedback('', '');
        const saveBtn = this._el('auth-set-save');
        if (saveBtn) {
            saveBtn.disabled = true;
            saveBtn.textContent = this._t('auth.saving');
        }

        try {
            const resp = await apiFetch('/api/auth/settings', {
                method: 'POST',
                body: JSON.stringify({
                    enabled,
                    username,
                    current_password: currentPassword,
                    new_password: newPassword,
                    session_ttl_hours: ttlHours,
                    allow_public_ip: allowPublicIp,
                }),
            });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) {
                this._setFeedback('error', this._mapErrorCode(data.code, data.detail || `HTTP ${resp.status}`));
                return;
            }
            this._state = Object.assign({}, this._state, data);
            this._renderTopBar();
            this._renderModal();
            this._setFeedback(
                'success',
                this._state.enabled
                    ? this._t('auth.save_success_enabled')
                    : this._t('auth.save_success_disabled')
            );
        } catch (err) {
            this._setFeedback('error', this._fmt('auth.err_request_failed', { detail: err?.message || '' }));
        } finally {
            this._saving = false;
            if (saveBtn) {
                saveBtn.textContent = this._t('auth.save');
            }
            this._syncFormAvailability();
        }
    },

    async revokeAllOtherSessions() {
        if (this._saving || !this._state.enabled) return;
        this._saving = true;
        this._syncFormAvailability();
        try {
            const resp = await apiFetch('/api/auth/revoke-all', { method: 'POST' });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) {
                this._setFeedback('error', this._fmt('auth.err_request_failed', { detail: data.detail || '' }));
                return;
            }
            this._setFeedback('success', this._t('auth.revoke_all_success'));
        } catch (err) {
            this._setFeedback('error', this._fmt('auth.err_request_failed', { detail: err?.message || '' }));
        } finally {
            this._saving = false;
            this._syncFormAvailability();
        }
    },

    async copyPortalUrl() {
        const url = this._portalAbsoluteUrl();
        const btn = this._el('auth-copy-url-btn');
        try {
            if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
                await navigator.clipboard.writeText(url);
            }
            if (btn) {
                btn.textContent = this._t('auth.copied');
                setTimeout(() => {
                    btn.textContent = this._t('auth.copy_url');
                }, 1500);
            }
        } catch (_err) {
            // 剪贴板权限受限时静默忽略
        }
    },

    _setGuestListFeedback(kind, message) {
        const box = this._el('guest-list-feedback');
        if (!box) return;
        if (!message) {
            box.hidden = true;
            box.textContent = '';
            box.className = 'auth-feedback';
            return;
        }
        box.hidden = false;
        box.textContent = message;
        box.className = `auth-feedback ${kind === 'error' ? 'is-error' : 'is-success'}`;
    },

    _setGuestEditorFeedback(kind, message) {
        const box = this._el('guest-editor-feedback');
        if (!box) return;
        if (!message) {
            box.hidden = true;
            box.textContent = '';
            box.className = 'auth-feedback';
            return;
        }
        box.hidden = false;
        box.textContent = message;
        box.className = `auth-feedback ${kind === 'error' ? 'is-error' : 'is-success'}`;
    },

    _showGuestListView() {
        const listView = this._el('guest-list-view');
        const editorForm = this._el('guest-editor-form');
        if (listView) listView.hidden = false;
        if (editorForm) editorForm.hidden = true;
    },

    _showGuestEditorView() {
        const listView = this._el('guest-list-view');
        const editorForm = this._el('guest-editor-form');
        if (listView) listView.hidden = true;
        if (editorForm) editorForm.hidden = false;
    },

    async loadGuests() {
        if (this._isGuestSession()) return false;
        const offBanner = this._el('guest-auth-off-banner');
        try {
            const resp = await apiFetch('/api/auth/guests', { method: 'GET' });
            if (!resp || !resp.ok) {
                this._setGuestListFeedback('error', this._t('auth.err_load_failed'));
                return false;
            }
            const data = await resp.json();
            this._guests = Array.isArray(data.guests) ? data.guests : [];
            this._state.guest_count = this._guests.length;
            if (typeof data.auth_enabled === 'boolean') {
                this._state.enabled = data.auth_enabled;
            }
            if (offBanner) offBanner.hidden = Boolean(this._state.enabled);
            this._renderTopBar();
            this._renderGuestList();
            return true;
        } catch (_err) {
            this._setGuestListFeedback('error', this._t('auth.err_load_failed'));
            return false;
        }
    },

    _buildGuestSummaryChips(guest) {
        const chips = [];
        const p = guest.policy || {};
        const areas = p.areas || {};
        const caps = p.capabilities || {};
        if (p.folder_scope === 'all') {
            chips.push(this._t('auth.guest_summary_all_folders', '全部目录'));
        } else {
            const cnt = Array.isArray(p.allowed_folders) ? p.allowed_folders.length : 0;
            chips.push(this._fmt('auth.guest_summary_folders_n', { count: cnt }, `${cnt} 个目录`));
        }
        if (p.tag_scope === 'selected') {
            const tcnt = Array.isArray(p.allowed_tags) ? p.allowed_tags.length : 0;
            chips.push(this._fmt('auth.guest_summary_tags_n', { count: tcnt }, `${tcnt} 个白名单标签`));
        }
        const areaMap = [
            ['folders', 'auth.guest_area_folders', '文件目录'],
            ['favorites', 'auth.guest_area_favorites', '收藏夹'],
            ['tags', 'auth.guest_area_tags', '标签'],
            ['persons', 'auth.guest_area_persons', '人物'],
            ['search', 'auth.guest_area_search', '搜索'],
            ['timeline', 'auth.guest_area_timeline', '时间线'],
        ];
        areaMap.forEach(([key, i18nKey, fallback]) => {
            if (areas[key]) chips.push(this._t(i18nKey, fallback));
        });
        if (caps.allow_download) chips.push(this._t('auth.guest_cap_download', '可下载').split('（')[0]);
        if (caps.allow_description) chips.push(this._t('auth.guest_cap_description', '可看描述').split('（')[0]);
        return chips;
    },

    _renderGuestList() {
        const container = this._el('guest-list-container');
        if (!container || typeof document === 'undefined') return;
        container.innerHTML = '';
        if (!this._guests.length) {
            const empty = document.createElement('div');
            empty.className = 'guest-empty-hint';
            empty.textContent = this._t('auth.guest_empty');
            container.appendChild(empty);
            return;
        }
        this._guests.forEach(guest => {
            const card = document.createElement('div');
            card.className = `guest-card${guest.enabled ? '' : ' is-disabled'}`;

            const head = document.createElement('div');
            head.className = 'guest-card-head';

            const identity = document.createElement('div');
            identity.className = 'guest-card-identity';
            const nameEl = document.createElement('span');
            nameEl.className = 'guest-card-name';
            nameEl.textContent = guest.display_name || guest.username;
            identity.appendChild(nameEl);
            if (guest.display_name) {
                const userEl = document.createElement('span');
                userEl.className = 'guest-card-user';
                userEl.textContent = `@${guest.username}`;
                identity.appendChild(userEl);
            }
            const statusBadge = document.createElement('span');
            statusBadge.className = `guest-status-badge ${guest.enabled ? 'is-on' : 'is-off'}`;
            statusBadge.textContent = guest.enabled
                ? this._t('auth.guest_status_enabled', '已启用')
                : this._t('auth.guest_status_disabled', '已停用');
            identity.appendChild(statusBadge);
            head.appendChild(identity);

            const actions = document.createElement('div');
            actions.className = 'guest-card-actions';

            const editBtn = document.createElement('button');
            editBtn.type = 'button';
            editBtn.textContent = this._t('auth.guest_edit', '编辑');
            editBtn.addEventListener('click', () => this.openGuestEditor(guest));
            actions.appendChild(editBtn);

            const toggleBtn = document.createElement('button');
            toggleBtn.type = 'button';
            toggleBtn.textContent = guest.enabled
                ? this._t('auth.guest_disable', '停用')
                : this._t('auth.guest_enable', '启用');
            toggleBtn.addEventListener('click', () => { void this.toggleGuestEnabled(guest); });
            actions.appendChild(toggleBtn);

            const revokeBtn = document.createElement('button');
            revokeBtn.type = 'button';
            revokeBtn.textContent = this._t('auth.guest_revoke', '踢下线');
            revokeBtn.addEventListener('click', () => { void this.revokeGuest(guest); });
            actions.appendChild(revokeBtn);

            const delBtn = document.createElement('button');
            delBtn.type = 'button';
            delBtn.className = 'auth-btn-danger-ghost';
            delBtn.textContent = this._t('auth.guest_delete', '删除');
            delBtn.addEventListener('click', () => { void this.deleteGuest(guest); });
            actions.appendChild(delBtn);

            head.appendChild(actions);
            card.appendChild(head);

            const chipsWrap = document.createElement('div');
            chipsWrap.className = 'guest-summary-chips';
            this._buildGuestSummaryChips(guest).forEach(text => {
                const chip = document.createElement('span');
                chip.className = 'guest-summary-chip';
                chip.textContent = text;
                chipsWrap.appendChild(chip);
            });
            card.appendChild(chipsWrap);
            container.appendChild(card);
        });
    },

    _syncGuestEditorVisibility() {
        const searchArea = this._el('guest-area-search');
        const searchBox = this._el('guest-search-modes-box');
        if (searchBox) searchBox.hidden = !(searchArea && searchArea.checked);

        const folderSelectedRadio = this._el('guest-folder-scope-selected');
        const folderWrap = this._el('guest-folder-picker-wrap');
        if (folderWrap) folderWrap.hidden = !(folderSelectedRadio && folderSelectedRadio.checked);

        const tagSelectedRadio = this._el('guest-tag-scope-selected');
        const tagWrap = this._el('guest-tag-picker-wrap');
        const showTagPicker = Boolean(tagSelectedRadio && tagSelectedRadio.checked);
        if (tagWrap) tagWrap.hidden = !showTagPicker;
        if (showTagPicker && !this._tagCatalogLoaded) {
            void this._loadTagCatalogForPicker();
        }
    },

    _normalizeFolderInput(raw) {
        const cleaned = String(raw || '').trim().replace(/\\/g, '/').replace(/^\/+|\/+$/g, '');
        if (!cleaned) return '';
        const parts = cleaned.split('/').filter(p => p && p !== '.');
        if (parts.some(p => p === '..')) return '';
        return parts.join('/');
    },

    _addSelectedFolder(path) {
        const norm = this._normalizeFolderInput(path);
        if (!norm) return;
        if (!this._selectedFolders.includes(norm)) {
            this._selectedFolders.push(norm);
            this._selectedFolders.sort();
        }
        this._renderSelectedFolders();
        this._syncFolderBrowserSelection();
    },

    _removeSelectedFolder(path) {
        this._selectedFolders = this._selectedFolders.filter(p => p !== path);
        this._renderSelectedFolders();
        this._syncFolderBrowserSelection();
    },

    _renderSelectedFolders() {
        const box = this._el('guest-selected-folders');
        if (!box || typeof document === 'undefined') return;
        box.innerHTML = '';
        if (!this._selectedFolders.length) {
            const empty = document.createElement('span');
            empty.className = 'guest-chip-empty';
            empty.textContent = this._t('auth.guest_folders_empty');
            box.appendChild(empty);
            return;
        }
        this._selectedFolders.forEach(folder => {
            const chip = document.createElement('span');
            chip.className = 'guest-chip';
            const txt = document.createElement('span');
            txt.className = 'guest-chip-text';
            txt.textContent = folder;
            txt.title = folder;
            const rm = document.createElement('button');
            rm.type = 'button';
            rm.className = 'guest-chip-remove';
            rm.textContent = '×';
            rm.addEventListener('click', () => this._removeSelectedFolder(folder));
            chip.appendChild(txt);
            chip.appendChild(rm);
            box.appendChild(chip);
        });
    },

    _syncFolderBrowserSelection() {
        const browser = this._el('guest-folder-browser');
        if (!browser || typeof browser.querySelectorAll !== 'function') return;
        browser.querySelectorAll('.guest-pick-btn[data-folder-path]').forEach(btn => {
            const fp = btn.dataset.folderPath || '';
            const selected = this._selectedFolders.includes(fp);
            btn.classList.toggle('is-selected', selected);
            btn.textContent = selected ? '✓' : '+';
        });
    },

    async _loadFolderBrowserLevel(relPath, container) {
        if (!container || typeof document === 'undefined') return;
        try {
            const resp = await apiFetch(`/api/file_tree?path=${encodeURIComponent(relPath || '')}`, { method: 'GET' });
            if (!resp || !resp.ok) return;
            const nodes = await resp.json();
            container.innerHTML = '';
            if (!Array.isArray(nodes) || !nodes.length) {
                if (!relPath) {
                    const empty = document.createElement('div');
                    empty.className = 'auth-status-meta';
                    empty.style.padding = '6px';
                    empty.textContent = this._t('gallery.no_files', '暂无目录');
                    container.appendChild(empty);
                }
                return;
            }
            nodes.forEach(node => {
                const rawPath = (node.data && node.data.path) || node.id || '';
                const normPath = this._normalizeFolderInput(rawPath);
                if (!normPath) return;

                const wrap = document.createElement('div');
                const row = document.createElement('div');
                row.className = 'guest-folder-row';

                const main = document.createElement('div');
                main.className = 'guest-folder-main';

                const expBtn = document.createElement('button');
                expBtn.type = 'button';
                expBtn.className = 'guest-folder-expand';
                expBtn.textContent = node.children ? '▸' : '·';
                expBtn.disabled = !node.children;
                main.appendChild(expBtn);

                const nameSpan = document.createElement('span');
                nameSpan.className = 'guest-folder-name';
                nameSpan.textContent = node.text || (node.data && node.data.name) || normPath;
                nameSpan.title = normPath;
                main.appendChild(nameSpan);

                const pickBtn = document.createElement('button');
                pickBtn.type = 'button';
                pickBtn.className = 'guest-pick-btn';
                pickBtn.dataset.folderPath = normPath;
                const isSel = this._selectedFolders.includes(normPath);
                pickBtn.classList.toggle('is-selected', isSel);
                pickBtn.textContent = isSel ? '✓' : '+';
                pickBtn.addEventListener('click', () => {
                    if (this._selectedFolders.includes(normPath)) {
                        this._removeSelectedFolder(normPath);
                    } else {
                        this._addSelectedFolder(normPath);
                    }
                });

                row.appendChild(main);
                row.appendChild(pickBtn);
                wrap.appendChild(row);

                if (node.children) {
                    const childrenEl = document.createElement('div');
                    childrenEl.className = 'guest-folder-children';
                    childrenEl.hidden = true;
                    let loaded = false;
                    expBtn.addEventListener('click', async () => {
                        const willOpen = childrenEl.hidden;
                        childrenEl.hidden = !willOpen;
                        expBtn.textContent = willOpen ? '▾' : '▸';
                        if (willOpen && !loaded) {
                            loaded = true;
                            await this._loadFolderBrowserLevel(normPath, childrenEl);
                        }
                    });
                    wrap.appendChild(childrenEl);
                }
                container.appendChild(wrap);
            });
        } catch (_err) {
            // ignore transient folder browser errors
        }
    },

    _addSelectedTag(tagKey) {
        const key = String(tagKey || '').trim();
        if (!key) return;
        if (!this._selectedTags.includes(key)) {
            this._selectedTags.push(key);
            this._selectedTags.sort();
        }
        this._renderSelectedTags();
        this._renderTagBrowser(this._el('guest-tag-search-input')?.value || '');
    },

    _removeSelectedTag(tagKey) {
        this._selectedTags = this._selectedTags.filter(t => t !== tagKey);
        this._renderSelectedTags();
        this._renderTagBrowser(this._el('guest-tag-search-input')?.value || '');
    },

    _renderSelectedTags() {
        const box = this._el('guest-selected-tags');
        if (!box || typeof document === 'undefined') return;
        box.innerHTML = '';
        if (!this._selectedTags.length) {
            const empty = document.createElement('span');
            empty.className = 'guest-chip-empty';
            empty.textContent = this._t('auth.guest_tags_empty');
            box.appendChild(empty);
            return;
        }
        this._selectedTags.forEach(tagKey => {
            const chip = document.createElement('span');
            chip.className = 'guest-chip';
            const txt = document.createElement('span');
            txt.className = 'guest-chip-text';
            txt.textContent = this._tagLabelByKey.get(tagKey) || tagKey;
            txt.title = tagKey;
            const rm = document.createElement('button');
            rm.type = 'button';
            rm.className = 'guest-chip-remove';
            rm.textContent = '×';
            rm.addEventListener('click', () => this._removeSelectedTag(tagKey));
            chip.appendChild(txt);
            chip.appendChild(rm);
            box.appendChild(chip);
        });
    },

    async _loadTagCatalogForPicker() {
        const locale = (typeof GalleryI18n !== 'undefined' && GalleryI18n.locale === 'en') ? 'en' : 'zh';
        try {
            let items = [];
            if (typeof TagCatalogStore !== 'undefined' && typeof TagCatalogStore.getCatalog === 'function') {
                const payload = await TagCatalogStore.getCatalog(locale, {});
                items = Array.isArray(payload?.items) ? payload.items : [];
            } else {
                const resp = await apiFetch(`/api/tags?lang=${locale}`, { method: 'GET' });
                if (resp && resp.ok) {
                    const data = await resp.json();
                    items = Array.isArray(data) ? data : (Array.isArray(data?.items) ? data.items : []);
                }
            }
            this._tagCatalogItems = items;
            this._tagLabelByKey = new Map();
            items.forEach(item => {
                if (!item || !item.id) return;
                const display = item.display_name || item.name_zh || item.name || item.id;
                this._tagLabelByKey.set(item.id, `${display} [${item.source || ''}]`);
            });
            this._tagCatalogLoaded = true;
            this._renderSelectedTags();
            this._renderTagBrowser(this._el('guest-tag-search-input')?.value || '');
        } catch (_err) {
            // ignore
        }
    },

    _renderTagBrowser(query) {
        const browser = this._el('guest-tag-browser');
        if (!browser || typeof document === 'undefined') return;
        browser.innerHTML = '';
        const q = String(query || '').trim().toLowerCase();
        const matches = [];
        for (let i = 0; i < this._tagCatalogItems.length; i += 1) {
            const item = this._tagCatalogItems[i];
            if (!item || !item.id) continue;
            if (q) {
                const hay = `${item.id} ${item.name || ''} ${item.display_name || ''} ${item.name_zh || ''} ${item.name_en || ''}`.toLowerCase();
                if (!hay.includes(q)) continue;
            }
            matches.push(item);
            if (matches.length >= 60) break;
        }
        if (!matches.length) {
            const empty = document.createElement('div');
            empty.className = 'auth-status-meta';
            empty.style.padding = '6px';
            empty.textContent = this._t('gallery.no_files', '暂无匹配标签');
            browser.appendChild(empty);
            return;
        }
        matches.forEach(item => {
            const row = document.createElement('div');
            row.className = 'guest-tag-row';
            const label = document.createElement('span');
            label.className = 'guest-tag-label';
            const display = item.display_name || item.name_zh || item.name || item.id;
            label.textContent = `${display} (${item.source || ''})`;
            label.title = `${display} · ${item.id}`;
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'guest-pick-btn';
            const sel = this._selectedTags.includes(item.id);
            btn.classList.toggle('is-selected', sel);
            btn.textContent = sel ? '✓' : '+';
            btn.addEventListener('click', () => {
                if (this._selectedTags.includes(item.id)) {
                    this._removeSelectedTag(item.id);
                } else {
                    this._addSelectedTag(item.id);
                }
            });
            row.appendChild(label);
            row.appendChild(btn);
            browser.appendChild(row);
        });
    },

    openGuestEditor(guest = null) {
        this._editingGuestId = guest ? guest.id : null;
        this._setGuestEditorFeedback('', '');
        const titleEl = this._el('guest-editor-title');
        if (titleEl) {
            titleEl.textContent = guest
                ? this._t('auth.guest_editor_edit', '编辑访客账号')
                : this._t('auth.guest_editor_create', '新建访客账号');
        }
        const p = (guest && guest.policy) || {};
        const areas = p.areas || {};
        const sm = p.search_modes || {};
        const caps = p.capabilities || {};

        const setVal = (id, v) => { const el = this._el(id); if (el) el.value = v; };
        const setChk = (id, v) => { const el = this._el(id); if (el) el.checked = Boolean(v); };

        setVal('guest-edit-username', guest ? (guest.username || '') : '');
        setVal('guest-edit-display-name', guest ? (guest.display_name || '') : '');
        setVal('guest-edit-password', '');
        const pwEl = this._el('guest-edit-password');
        if (pwEl) {
            pwEl.placeholder = guest
                ? this._t('auth.new_password_placeholder')
                : this._t('auth.new_password_initial_placeholder');
        }
        setChk('guest-edit-enabled', guest ? guest.enabled !== false : true);

        setChk('guest-area-folders', guest ? areas.folders : true);
        setChk('guest-area-favorites', guest ? areas.favorites : false);
        setChk('guest-area-tags', guest ? areas.tags : true);
        setChk('guest-area-persons', guest ? areas.persons : false);
        setChk('guest-area-search', guest ? areas.search : true);
        setChk('guest-area-timeline', guest ? areas.timeline : true);

        setChk('guest-search-filename', guest ? sm.filename : true);
        setChk('guest-search-description', guest ? sm.description : false);
        setChk('guest-search-color', guest ? sm.color : true);
        setChk('guest-search-image', guest ? sm.image : false);
        setChk('guest-search-video-image', guest ? sm.video_image : false);

        setChk('guest-cap-download', guest ? caps.allow_download : false);
        setChk('guest-cap-description', guest ? caps.allow_description : false);

        const folderScope = (p.folder_scope === 'all') ? 'all' : 'selected';
        setChk('guest-folder-scope-selected', folderScope === 'selected');
        setChk('guest-folder-scope-all', folderScope === 'all');
        this._selectedFolders = Array.isArray(p.allowed_folders) ? [...p.allowed_folders] : [];

        const tagScope = (p.tag_scope === 'selected') ? 'selected' : 'all';
        setChk('guest-tag-scope-all', tagScope === 'all');
        setChk('guest-tag-scope-selected', tagScope === 'selected');
        this._selectedTags = Array.isArray(p.allowed_tags) ? [...p.allowed_tags] : [];

        setVal('guest-folder-manual-input', '');
        setVal('guest-tag-search-input', '');

        this._renderSelectedFolders();
        this._renderSelectedTags();
        this._syncGuestEditorVisibility();
        this._showGuestEditorView();

        if (!this._folderBrowserLoaded) {
            this._folderBrowserLoaded = true;
            void this._loadFolderBrowserLevel('', this._el('guest-folder-browser'));
        } else {
            this._syncFolderBrowserSelection();
        }
    },

    _collectGuestPolicyFromEditor() {
        const isChk = (id) => Boolean(this._el(id)?.checked);
        return {
            areas: {
                folders: isChk('guest-area-folders'),
                favorites: isChk('guest-area-favorites'),
                tags: isChk('guest-area-tags'),
                persons: isChk('guest-area-persons'),
                search: isChk('guest-area-search'),
                timeline: isChk('guest-area-timeline'),
            },
            search_modes: {
                filename: isChk('guest-search-filename'),
                description: isChk('guest-search-description'),
                color: isChk('guest-search-color'),
                image: isChk('guest-search-image'),
                video_image: isChk('guest-search-video-image'),
            },
            capabilities: {
                allow_download: isChk('guest-cap-download'),
                allow_description: isChk('guest-cap-description'),
            },
            folder_scope: isChk('guest-folder-scope-all') ? 'all' : 'selected',
            allowed_folders: [...this._selectedFolders],
            tag_scope: isChk('guest-tag-scope-selected') ? 'selected' : 'all',
            allowed_tags: [...this._selectedTags],
        };
    },

    async saveGuest(event) {
        if (event && typeof event.preventDefault === 'function') event.preventDefault();
        if (this._guestSaving || this._isGuestSession()) return;

        const username = (this._el('guest-edit-username')?.value || '').trim();
        const displayName = (this._el('guest-edit-display-name')?.value || '').trim();
        const password = this._el('guest-edit-password')?.value || '';
        const enabled = Boolean(this._el('guest-edit-enabled')?.checked);

        if (!username) {
            this._setGuestEditorFeedback('error', this._t('auth.err_username_required'));
            return;
        }
        if (!this._editingGuestId && password.length < 6) {
            this._setGuestEditorFeedback('error', this._t('auth.err_password_too_short'));
            return;
        }
        if (this._editingGuestId && password && password.length < 6) {
            this._setGuestEditorFeedback('error', this._t('auth.err_password_too_short'));
            return;
        }

        const policy = this._collectGuestPolicyFromEditor();
        const isEdit = Boolean(this._editingGuestId);
        const url = isEdit ? `/api/auth/guests/${encodeURIComponent(this._editingGuestId)}` : '/api/auth/guests';
        const method = isEdit ? 'PUT' : 'POST';
        const body = isEdit
            ? { username, display_name: displayName, new_password: password, enabled, policy }
            : { username, display_name: displayName, password, enabled, policy };

        this._guestSaving = true;
        this._setGuestEditorFeedback('', '');
        const saveBtn = this._el('guest-edit-save');
        if (saveBtn) saveBtn.disabled = true;

        try {
            const resp = await apiFetch(url, { method, body: JSON.stringify(body) });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) {
                this._setGuestEditorFeedback('error', this._mapErrorCode(data.code, data.detail || `HTTP ${resp.status}`));
                return;
            }
            await this.loadGuests();
            this._showGuestListView();
            this._setGuestListFeedback('success', this._t('auth.guest_saved'));
        } catch (err) {
            this._setGuestEditorFeedback('error', this._fmt('auth.err_request_failed', { detail: err?.message || '' }));
        } finally {
            this._guestSaving = false;
            if (saveBtn) saveBtn.disabled = false;
        }
    },

    async toggleGuestEnabled(guest) {
        if (!guest || this._guestSaving) return;
        this._guestSaving = true;
        try {
            const resp = await apiFetch(`/api/auth/guests/${encodeURIComponent(guest.id)}`, {
                method: 'PUT',
                body: JSON.stringify({ enabled: !guest.enabled }),
            });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) {
                this._setGuestListFeedback('error', this._mapErrorCode(data.code, data.detail || ''));
                return;
            }
            await this.loadGuests();
            this._setGuestListFeedback('success', this._t('auth.guest_saved'));
        } finally {
            this._guestSaving = false;
        }
    },

    async revokeGuest(guest) {
        if (!guest || this._guestSaving) return;
        this._guestSaving = true;
        try {
            const resp = await apiFetch(`/api/auth/guests/${encodeURIComponent(guest.id)}/revoke`, { method: 'POST' });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) {
                this._setGuestListFeedback('error', this._mapErrorCode(data.code, data.detail || ''));
                return;
            }
            this._setGuestListFeedback('success', this._fmt('auth.guest_revoke_success', { username: guest.username }));
        } finally {
            this._guestSaving = false;
        }
    },

    async deleteGuest(guest) {
        if (!guest || this._guestSaving) return;
        const msg = this._fmt('auth.guest_delete_confirm', { username: guest.username });
        if (typeof confirm === 'function' && !confirm(msg)) return;
        this._guestSaving = true;
        try {
            const resp = await apiFetch(`/api/auth/guests/${encodeURIComponent(guest.id)}`, { method: 'DELETE' });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) {
                this._setGuestListFeedback('error', this._mapErrorCode(data.code, data.detail || ''));
                return;
            }
            await this.loadGuests();
            this._setGuestListFeedback('success', this._fmt('auth.guest_deleted', { username: guest.username }));
        } finally {
            this._guestSaving = false;
        }
    },

    init() {
        if (this._initialized) return;
        this._initialized = true;

        if (typeof window !== 'undefined' && window.__CONFIG__) {
            this._state.enabled = Boolean(window.__CONFIG__.AUTH_ENABLED);
            this._state.role = window.__CONFIG__.AUTH_ROLE || 'admin';
            this._state.current_user = window.__CONFIG__.AUTH_USER || null;
            this._state.display_name = window.__CONFIG__.AUTH_DISPLAY_NAME || null;
        }
        this._renderTopBar();

        const portalBtn = this._el('btn-auth-portal');
        if (portalBtn && !this._isGuestSession()) {
            portalBtn.addEventListener('click', () => {
                void this.openModal();
            });
        }
        const tabAdmin = this._el('auth-tab-admin');
        if (tabAdmin) {
            tabAdmin.addEventListener('click', () => this.switchTab('admin'));
        }
        const tabGuests = this._el('auth-tab-guests');
        if (tabGuests) {
            tabGuests.addEventListener('click', () => this.switchTab('guests'));
        }
        const addGuestBtn = this._el('btn-guest-add');
        if (addGuestBtn) {
            addGuestBtn.addEventListener('click', () => this.openGuestEditor(null));
        }
        const backGuestBtn = this._el('btn-guest-back');
        if (backGuestBtn) {
            backGuestBtn.addEventListener('click', () => this._showGuestListView());
        }
        const cancelGuestBtn = this._el('guest-edit-cancel');
        if (cancelGuestBtn) {
            cancelGuestBtn.addEventListener('click', () => this._showGuestListView());
        }
        const guestForm = this._el('guest-editor-form');
        if (guestForm) {
            guestForm.addEventListener('submit', (ev) => { void this.saveGuest(ev); });
        }
        ['guest-area-search', 'guest-folder-scope-selected', 'guest-folder-scope-all', 'guest-tag-scope-all', 'guest-tag-scope-selected'].forEach(id => {
            const el = this._el(id);
            if (el) el.addEventListener('change', () => this._syncGuestEditorVisibility());
        });
        const manualAddBtn = this._el('guest-folder-manual-add');
        const manualInput = this._el('guest-folder-manual-input');
        if (manualAddBtn && manualInput) {
            manualAddBtn.addEventListener('click', () => {
                const val = manualInput.value;
                if (val.trim()) {
                    this._addSelectedFolder(val);
                    manualInput.value = '';
                }
            });
            manualInput.addEventListener('keydown', (ev) => {
                if (ev.key === 'Enter') {
                    ev.preventDefault();
                    manualAddBtn.click();
                }
            });
        }
        const tagSearchInput = this._el('guest-tag-search-input');
        if (tagSearchInput) {
            tagSearchInput.addEventListener('input', () => {
                this._renderTagBrowser(tagSearchInput.value);
            });
        }
        const closeBtn = this._el('auth-modal-close');
        if (closeBtn) {
            closeBtn.addEventListener('click', () => this.closeModal());
        }
        const backdrop = this._el('auth-modal-backdrop');
        if (backdrop) {
            backdrop.addEventListener('click', () => this.closeModal());
        }
        const form = this._el('auth-settings-form');
        if (form) {
            form.addEventListener('submit', (ev) => {
                void this.saveSettings(ev);
            });
        }
        const enabledEl = this._el('auth-set-enabled');
        if (enabledEl) {
            enabledEl.addEventListener('change', () => this._syncFormAvailability());
        }
        const newPwEl = this._el('auth-set-new-password');
        if (newPwEl) {
            newPwEl.addEventListener('input', () => this._renderStrength());
        }
        const ttlEl = this._el('auth-set-ttl-hours');
        if (ttlEl) {
            ttlEl.addEventListener('input', () => this._syncFormAvailability());
        }
        document.querySelectorAll('.auth-ttl-preset').forEach(btn => {
            btn.addEventListener('click', () => {
                if (ttlEl && !ttlEl.disabled) {
                    ttlEl.value = String(btn.dataset.hours || '168');
                    this._syncFormAvailability();
                }
            });
        });
        document.querySelectorAll('.auth-eye-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const target = this._el(btn.dataset.target || '');
                if (!target) return;
                target.type = target.type === 'password' ? 'text' : 'password';
            });
        });
        const copyBtn = this._el('auth-copy-url-btn');
        if (copyBtn) {
            copyBtn.addEventListener('click', () => {
                void this.copyPortalUrl();
            });
        }
        const revokeBtn = this._el('auth-set-revoke-all');
        if (revokeBtn) {
            revokeBtn.addEventListener('click', () => {
                void this.revokeAllOtherSessions();
            });
        }
        const lockNowBtn = this._el('auth-set-lock-now');
        if (lockNowBtn) {
            lockNowBtn.addEventListener('click', () => {
                if (typeof AuthGuard !== 'undefined') {
                    void AuthGuard.logout();
                }
            });
        }
        document.addEventListener('keydown', (ev) => {
            if (ev.key === 'Escape' && this.isOpen()) {
                this.closeModal();
            }
        });
        window.addEventListener('gallery:locale-changed', () => {
            this._renderTopBar();
            if (this.isOpen()) {
                this._renderModal();
                if (this._activeTab === 'guests') {
                    this._renderGuestList();
                }
            }
        });

        if (!this._isGuestSession()) {
            void this.refreshStatus();
        }
    },
};

if (typeof document !== 'undefined') {
    document.addEventListener('DOMContentLoaded', () => {
        if (typeof GalleryI18n !== 'undefined' && GalleryI18n.ready && typeof GalleryI18n.ready.then === 'function') {
            GalleryI18n.ready.then(() => AuthPortal.init());
        } else {
            AuthPortal.init();
        }
    });
}
