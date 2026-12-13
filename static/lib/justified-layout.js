/*!
 * justified-layout - Flickr's Justified Layout algorithm (browser standalone)
 * Copyright 2019 SmugMug, Inc. MIT License.
 * Converted from CommonJS to browser global.
 */
(function (root) {
    'use strict';

    // ── Row ──
    function Row(params) {
        this.top = params.top;
        this.left = params.left;
        this.width = params.width;
        this.spacing = params.spacing;
        this.targetRowHeight = params.targetRowHeight;
        this.targetRowHeightTolerance = params.targetRowHeightTolerance;
        this.minAspectRatio = this.width / params.targetRowHeight * (1 - params.targetRowHeightTolerance);
        this.maxAspectRatio = this.width / params.targetRowHeight * (1 + params.targetRowHeightTolerance);
        this.edgeCaseMinRowHeight = params.edgeCaseMinRowHeight;
        this.edgeCaseMaxRowHeight = params.edgeCaseMaxRowHeight;
        this.widowLayoutStyle = params.widowLayoutStyle;
        this.isBreakoutRow = params.isBreakoutRow;
        this.items = [];
        this.height = 0;
    }

    Row.prototype = {
        addItem: function (itemData) {
            var newItems = this.items.concat(itemData);
            var rowWidthWithoutSpacing = this.width - (newItems.length - 1) * this.spacing;
            var newAspectRatio = newItems.reduce(function (sum, item) { return sum + item.aspectRatio; }, 0);
            var targetAspectRatio = rowWidthWithoutSpacing / this.targetRowHeight;

            if (this.isBreakoutRow && this.items.length === 0 && itemData.aspectRatio >= 1) {
                this.items.push(itemData);
                this.completeLayout(rowWidthWithoutSpacing / itemData.aspectRatio, 'justify');
                return true;
            }

            if (newAspectRatio < this.minAspectRatio) {
                this.items.push(Object.assign({}, itemData));
                return true;
            } else if (newAspectRatio > this.maxAspectRatio) {
                if (this.items.length === 0) {
                    this.items.push(Object.assign({}, itemData));
                    this.completeLayout(rowWidthWithoutSpacing / newAspectRatio, 'justify');
                    return true;
                }
                var previousRowWidthWithoutSpacing = this.width - (this.items.length - 1) * this.spacing;
                var previousAspectRatio = this.items.reduce(function (sum, item) { return sum + item.aspectRatio; }, 0);
                var previousTargetAspectRatio = previousRowWidthWithoutSpacing / this.targetRowHeight;
                if (Math.abs(newAspectRatio - targetAspectRatio) > Math.abs(previousAspectRatio - previousTargetAspectRatio)) {
                    this.completeLayout(previousRowWidthWithoutSpacing / previousAspectRatio, 'justify');
                    return false;
                } else {
                    this.items.push(Object.assign({}, itemData));
                    this.completeLayout(rowWidthWithoutSpacing / newAspectRatio, 'justify');
                    return true;
                }
            } else {
                this.items.push(Object.assign({}, itemData));
                this.completeLayout(rowWidthWithoutSpacing / newAspectRatio, 'justify');
                return true;
            }
        },

        isLayoutComplete: function () { return this.height > 0; },

        completeLayout: function (newHeight, widowLayoutStyle) {
            var itemWidthSum = this.left;
            var rowWidthWithoutSpacing = this.width - (this.items.length - 1) * this.spacing;
            var clampedToNativeRatio, clampedHeight;

            if (typeof widowLayoutStyle === 'undefined' || ['justify', 'center', 'left'].indexOf(widowLayoutStyle) < 0) {
                widowLayoutStyle = 'left';
            }
            clampedHeight = Math.max(this.edgeCaseMinRowHeight, Math.min(newHeight, this.edgeCaseMaxRowHeight));

            if (newHeight !== clampedHeight) {
                this.height = clampedHeight;
                clampedToNativeRatio = (rowWidthWithoutSpacing / clampedHeight) / (rowWidthWithoutSpacing / newHeight);
            } else {
                this.height = newHeight;
                clampedToNativeRatio = 1.0;
            }

            this.items.forEach(function (item) {
                item.top = this.top;
                item.width = item.aspectRatio * this.height * clampedToNativeRatio;
                item.height = this.height;
                item.left = itemWidthSum;
                itemWidthSum += item.width + this.spacing;
            }, this);

            if (widowLayoutStyle === 'justify') {
                itemWidthSum -= (this.spacing + this.left);
                var errorWidthPerItem = (itemWidthSum - this.width) / this.items.length;
                var roundedCumulativeErrors = this.items.map(function (item, i) {
                    return Math.round((i + 1) * errorWidthPerItem);
                });
                if (this.items.length === 1) {
                    this.items[0].width -= Math.round(errorWidthPerItem);
                } else {
                    this.items.forEach(function (item, i) {
                        if (i > 0) {
                            item.left -= roundedCumulativeErrors[i - 1];
                            item.width -= (roundedCumulativeErrors[i] - roundedCumulativeErrors[i - 1]);
                        } else {
                            item.width -= roundedCumulativeErrors[i];
                        }
                    });
                }
            } else if (widowLayoutStyle === 'center') {
                var centerOffset = (this.width - itemWidthSum) / 2;
                this.items.forEach(function (item) { item.left += centerOffset + this.spacing; }, this);
            }
        },

        forceComplete: function (fitToWidth, rowHeight) {
            if (typeof rowHeight === 'number') {
                this.completeLayout(rowHeight, this.widowLayoutStyle);
            } else {
                this.completeLayout(this.targetRowHeight, this.widowLayoutStyle);
            }
        },

        getItems: function () { return this.items; }
    };

    // ── Main ──
    function createNewRow(layoutConfig, layoutData) {
        var isBreakoutRow = false;
        if (layoutConfig.fullWidthBreakoutRowCadence !== false) {
            if (((layoutData._rows.length + 1) % layoutConfig.fullWidthBreakoutRowCadence) === 0) {
                isBreakoutRow = true;
            }
        }
        return new Row({
            top: layoutData._containerHeight,
            left: layoutConfig.containerPadding.left,
            width: layoutConfig.containerWidth - layoutConfig.containerPadding.left - layoutConfig.containerPadding.right,
            spacing: layoutConfig.boxSpacing.horizontal,
            targetRowHeight: layoutConfig.targetRowHeight,
            targetRowHeightTolerance: layoutConfig.targetRowHeightTolerance,
            edgeCaseMinRowHeight: 0.5 * layoutConfig.targetRowHeight,
            edgeCaseMaxRowHeight: 2 * layoutConfig.targetRowHeight,
            rightToLeft: false,
            isBreakoutRow: isBreakoutRow,
            widowLayoutStyle: layoutConfig.widowLayoutStyle
        });
    }

    function addRow(layoutConfig, layoutData, row) {
        layoutData._rows.push(row);
        layoutData._layoutItems = layoutData._layoutItems.concat(row.getItems());
        layoutData._containerHeight += row.height + layoutConfig.boxSpacing.vertical;
        return row.items;
    }

    function computeLayout(layoutConfig, layoutData, itemLayoutData) {
        var laidOutItems = [], itemAdded, currentRow, nextToLastRowHeight;

        if (layoutConfig.forceAspectRatio) {
            itemLayoutData.forEach(function (itemData) {
                itemData.forcedAspectRatio = true;
                itemData.aspectRatio = layoutConfig.forceAspectRatio;
            });
        }

        itemLayoutData.some(function (itemData, i) {
            if (isNaN(itemData.aspectRatio)) throw new Error("Item " + i + " has an invalid aspect ratio");
            if (!currentRow) currentRow = createNewRow(layoutConfig, layoutData);
            itemAdded = currentRow.addItem(itemData);

            if (currentRow.isLayoutComplete()) {
                laidOutItems = laidOutItems.concat(addRow(layoutConfig, layoutData, currentRow));
                if (layoutData._rows.length >= layoutConfig.maxNumRows) { currentRow = null; return true; }
                currentRow = createNewRow(layoutConfig, layoutData);
                if (!itemAdded) {
                    itemAdded = currentRow.addItem(itemData);
                    if (currentRow.isLayoutComplete()) {
                        laidOutItems = laidOutItems.concat(addRow(layoutConfig, layoutData, currentRow));
                        if (layoutData._rows.length >= layoutConfig.maxNumRows) { currentRow = null; return true; }
                        currentRow = createNewRow(layoutConfig, layoutData);
                    }
                }
            }
        });

        if (currentRow && currentRow.getItems().length && layoutConfig.showWidows) {
            if (layoutData._rows.length) {
                if (layoutData._rows[layoutData._rows.length - 1].isBreakoutRow) {
                    nextToLastRowHeight = layoutData._rows[layoutData._rows.length - 1].targetRowHeight;
                } else {
                    nextToLastRowHeight = layoutData._rows[layoutData._rows.length - 1].height;
                }
                currentRow.forceComplete(false, nextToLastRowHeight);
            } else {
                currentRow.forceComplete(false);
            }
            laidOutItems = laidOutItems.concat(addRow(layoutConfig, layoutData, currentRow));
            layoutConfig._widowCount = currentRow.getItems().length;
        }

        layoutData._containerHeight = layoutData._containerHeight - layoutConfig.boxSpacing.vertical;
        layoutData._containerHeight = layoutData._containerHeight + layoutConfig.containerPadding.bottom;

        return {
            containerHeight: layoutData._containerHeight,
            widowCount: layoutConfig._widowCount,
            boxes: layoutData._layoutItems
        };
    }

    root.justifiedLayout = function (input, config) {
        var defaults = {
            containerWidth: 1060, containerPadding: 10, boxSpacing: 10,
            targetRowHeight: 320, targetRowHeightTolerance: 0.25,
            maxNumRows: Number.POSITIVE_INFINITY, forceAspectRatio: false,
            showWidows: true, fullWidthBreakoutRowCadence: false, widowLayoutStyle: 'left'
        };
        config = config || {};
        var layoutConfig = Object.assign({}, defaults, config);

        var cp = layoutConfig.containerPadding, bs = layoutConfig.boxSpacing;
        layoutConfig.containerPadding = {
            top: (!isNaN(parseFloat(cp.top))) ? cp.top : cp,
            right: (!isNaN(parseFloat(cp.right))) ? cp.right : cp,
            bottom: (!isNaN(parseFloat(cp.bottom))) ? cp.bottom : cp,
            left: (!isNaN(parseFloat(cp.left))) ? cp.left : cp
        };
        layoutConfig.boxSpacing = {
            horizontal: (!isNaN(parseFloat(bs.horizontal))) ? bs.horizontal : bs,
            vertical: (!isNaN(parseFloat(bs.vertical))) ? bs.vertical : bs
        };

        var layoutData = {
            _layoutItems: [], _awakeItems: [], _inViewportItems: [],
            _leadingOrphans: [], _trailingOrphans: [],
            _containerHeight: layoutConfig.containerPadding.top,
            _rows: [], _orphans: []
        };
        layoutConfig._widowCount = 0;

        return computeLayout(layoutConfig, layoutData, input.map(function (item) {
            if (item.width && item.height) return { aspectRatio: item.width / item.height };
            return { aspectRatio: item };
        }));
    };

})(window);
