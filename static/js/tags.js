/**
 * AISmart Gallery - 标签管理 UI 模块
 * 查看器内 Tagify 组件集成
 */

const Tags = {
    tagifyInstance: null,
    currentFileId: null,
    _hydratingFileTags: false,
    _container: null,
    _localeBound: false,
    _autoState: 'tags.auto',

    /**
     * 初始化标签组件（在查看器打开时调用）
     */
    initForFile(fileId, container) {
        this.currentFileId = fileId;
        this._container = container;

        if (!container) return;

        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) {
            if (this.tagifyInstance) {
                try { this.tagifyInstance.destroy(); } catch (_) {}
                this.tagifyInstance = null;
            }
            container.innerHTML = `
                <h4><span data-i18n="sidebar.tags"></span></h4>
                <div id="viewer-readonly-tags" class="viewer-readonly-tags"></div>
            `;
            GalleryI18n.apply(container);
            void this._loadReadonlyFileTags(fileId);
            return;
        }

        container.innerHTML = `
            <h4><span data-i18n="sidebar.tags"></span>
                <button id="auto-tag-btn" class="viewer-btn-sm"
                    data-i18n-title="tags.auto_title"></button></h4>
            <input id="file-tags-input" data-i18n-placeholder="tags.add_placeholder" />
        `;
        GalleryI18n.apply(container);
        this._autoState = 'tags.auto';
        this._applyAutoButtonLocale();
        if (!this._localeBound) {
            window.addEventListener('gallery:locale-changed', () => {
                if (this._container) GalleryI18n.apply(this._container);
                this._applyAutoButtonLocale();
            });
            this._localeBound = true;
        }

        const input = document.getElementById('file-tags-input');
        if (!input || typeof Tagify === 'undefined') return;

        // 销毁旧实例
        if (this.tagifyInstance) {
            this.tagifyInstance.destroy();
        }

        this.tagifyInstance = new Tagify(input, {
            whitelist: [],
            dropdown: { maxItems: 20, enabled: 0 },
            editTags: { clicks: 2 },
        });

        // 加载全局标签池
        this._loadWhitelist();

        // 加载当前文件的标签
        this._loadFileTags(fileId);

        // 事件绑定
        this.tagifyInstance.on('add', (e) => {
            if (this._hydratingFileTags) return;
            this._addTag(fileId, e.detail.data.value);
        });

        this.tagifyInstance.on('remove', (e) => {
            this._removeTag(fileId, e.detail.data.value);
        });

        // AI 自动标签按钮
        const autoBtn = document.getElementById('auto-tag-btn');
        if (autoBtn) {
            autoBtn.addEventListener('click', () => this.autoTag(fileId));
        }
    },

    /**
     * AI 自动提取标签
     */
    _addTagsSilently(tagNames) {
        if (!this.tagifyInstance || !tagNames || !tagNames.length) return;
        this._hydratingFileTags = true;
        try {
            this.tagifyInstance.addTags(tagNames, true, true);
        } finally {
            this._hydratingFileTags = false;
        }
    },

    async autoTag(fileId) {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        const btn = document.getElementById('auto-tag-btn');
        if (btn) {
            btn.disabled = true;
            this._autoState = 'tags.recognizing';
            this._applyAutoButtonLocale();
        }

        try {
            // 优先用 WD Tagger（本地快速），视频/GIF 回退到 LLM
            const resp = await apiFetch(`/api/tags/wd/${fileId}`, { method: 'POST' });
            const data = await resp.json().catch(() => ({}));
            if (fileId !== this.currentFileId) return;

            if (!resp.ok) {
                // WD Tagger 不支持视频/GIF，回退到 LLM
                if (resp.status === 400) {
                    if (btn) {
                        this._autoState = 'tags.extracting_llm';
                        this._applyAutoButtonLocale();
                    }
                    const llmResp = await apiFetch(`/api/tags/auto/${fileId}`, { method: 'POST' });
                    const llmData = await llmResp.json().catch(() => ({}));
                    if (fileId !== this.currentFileId) return;
                    const extracted = llmResp.ok && Array.isArray(llmData.tags) ? llmData.tags : [];
                    if (extracted.length > 0 && this.tagifyInstance) {
                        this._addTagsSilently(extracted);
                        if (typeof Sidebar !== 'undefined' && Sidebar.refreshCounts) {
                            Sidebar.refreshCounts({refreshTags: true, refreshCatalog: true});
                        }
                    }
                    if (btn) {
                        btn.title = !llmResp.ok
                            ? GalleryI18n.t('tags.auto_failed')
                            : (extracted.length > 0
                                ? GalleryI18n.format('tags.added', {
                                    tags: extracted.join(GalleryI18n.t('common.list_separator')),
                                })
                                : GalleryI18n.t('tags.none_extracted'));
                    }
                    return;
                }
                alert(GalleryI18n.t('tags.auto_failed'));
                return;
            }

            const extracted = Array.isArray(data.tags) ? data.tags : [];
            if (extracted.length > 0 && this.tagifyInstance) {
                this._addTagsSilently(extracted);
                if (typeof Sidebar !== 'undefined' && Sidebar.refreshCounts) {
                    Sidebar.refreshCounts({refreshTags: true, refreshCatalog: true});
                }
            }

            const msg = extracted.length > 0
                ? GalleryI18n.format('tags.added', {
                    tags: extracted.join(GalleryI18n.t('common.list_separator')),
                })
                : GalleryI18n.t('tags.none_extracted');
            if (btn) btn.title = msg;
        } catch (e) {
            if (fileId !== this.currentFileId) return;
            console.error('自动标签失败:', e);
            alert(GalleryI18n.t('tags.auto_failed'));
        } finally {
            if (fileId === this.currentFileId) {
                if (btn) btn.disabled = false;
                this._autoState = 'tags.auto';
                this._applyAutoButtonLocale();
            }
        }
    },

    _applyAutoButtonLocale() {
        const button = document.getElementById('auto-tag-btn');
        if (button) button.textContent = GalleryI18n.t(this._autoState);
    },

    async _loadWhitelist() {
        try {
            // Sidebar owns the shared catalog request.  Opening a viewer must
            // not start another cold aggregation over the tag relations.
            let payload;
            if (typeof Sidebar !== 'undefined' && Sidebar.getTagCatalog) {
                payload = await Sidebar.getTagCatalog({
                    locale: window.GalleryI18n?.getLocale() || 'zh',
                });
            } else if (typeof globalThis !== 'undefined'
                && globalThis.__AISmartTagCatalogStore?.getCatalog) {
                payload = await globalThis.__AISmartTagCatalogStore.getCatalog(
                    window.GalleryI18n?.getLocale() || 'zh',
                    {wdMin: '0.75', ramMin: '0.75', sceneTopK: '5'},
                );
            } else {
                // Standalone/legacy page fallback (the normal page always has
                // Sidebar loaded before Tags).
                const response = await fetch('/api/tags');
                payload = await response.json();
            }
            const tags = Array.isArray(payload)
                ? payload
                : (Array.isArray(payload?.items) ? payload.items : []);
            if (this.tagifyInstance) {
                this.tagifyInstance.whitelist = tags.map(t => t.name);
            }
        } catch (e) {
            console.error('加载标签池失败:', e);
        }
    },

    async _loadReadonlyFileTags(fileId) {
        try {
            const doFetch = typeof apiFetch === 'function' ? apiFetch : fetch;
            const response = await doFetch(`/api/file_info/${fileId}`);
            if (!response.ok) return;
            const data = await response.json();
            if (fileId !== this.currentFileId) return;
            const listEl = document.getElementById('viewer-readonly-tags');
            if (!listEl) return;
            listEl.innerHTML = '';
            const tags = Array.isArray(data.tags) ? data.tags : [];
            if (!tags.length) {
                const empty = document.createElement('span');
                empty.className = 'auth-status-meta';
                empty.textContent = GalleryI18n.t('tags.empty', '暂无标签');
                listEl.appendChild(empty);
                return;
            }
            tags.forEach(t => {
                const pill = document.createElement('span');
                pill.className = 'viewer-readonly-tag';
                pill.textContent = t.display_name || t.name || t.id;
                listEl.appendChild(pill);
            });
        } catch (e) {
            console.error('加载只读文件标签失败:', e);
        }
    },

    async _loadFileTags(fileId) {
        try {
            const response = await fetch(`/api/file_info/${fileId}`);
            const data = await response.json();
            if (fileId !== this.currentFileId || !this.tagifyInstance) return;
            // 把已有标签回填到 Tagify 组件
            if (data.tags && data.tags.length > 0) {
                this._hydratingFileTags = true;
                try {
                    this.tagifyInstance.addTags(
                        data.tags.map(t => t.name),
                        true,  // clearInputOnAdd
                        true   // skipInvalid
                    );
                } finally {
                    this._hydratingFileTags = false;
                }
            }
        } catch (e) {
            console.error('加载文件标签失败:', e);
        }
    },

    async _addTag(fileId, tagName) {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        try {
            const response = await apiFetch('/api/file_tags', {
                method: 'POST',
                body: JSON.stringify({ file_id: fileId, tag_name: tagName }),
            });
            const result = response?.json ? await response.json().catch(() => ({})) : {};
            if (response?.ok && typeof Sidebar !== 'undefined') {
                if (Sidebar.upsertTagRow && result.tag) Sidebar.upsertTagRow(result.tag);
                if (Sidebar.refreshCounts) Sidebar.refreshCounts({refreshTags: true});
            }
        } catch (e) {
            console.error('添加标签失败:', e);
        }
    },

    async _removeTag(fileId, tagName) {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        try {
            const response = await apiFetch('/api/file_tags', {
                method: 'DELETE',
                body: JSON.stringify({ file_id: fileId, tag_name: tagName }),
            });
            if (response?.ok && typeof Sidebar !== 'undefined' && Sidebar.refreshCounts) {
                Sidebar.refreshCounts({refreshTags: true});
            }
        } catch (e) {
            console.error('删除标签失败:', e);
        }
    },
};
