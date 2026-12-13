// Natural-size panel packing. Columns keep their anchors until the viewport changes.
const PanelColumns = {
    arrange(items, viewport = {}, previousColumns = []) {
        const rawWidth = Number(viewport?.width);
        const rawHeight = Number(viewport?.height);
        const rawMargin = viewport?.margin === undefined ? 20 : Number(viewport.margin);
        const rawGap = viewport?.gap === undefined ? 12 : Number(viewport.gap);
        const width = Number.isFinite(rawWidth) && rawWidth > 0 ? rawWidth : 1;
        const height = Number.isFinite(rawHeight) && rawHeight > 0 ? rawHeight : 1;
        const margin = Number.isFinite(rawMargin) && rawMargin >= 0 ? rawMargin : 20;
        const gap = Number.isFinite(rawGap) && rawGap >= 0 ? rawGap : 12;

        const columns = (Array.isArray(previousColumns) ? previousColumns : [])
            .filter(column => column
                && Number.isFinite(Number(column.x))
                && Number.isFinite(Number(column.width))
                && Number(column.width) > 0)
            .map(column => ({
                ...column,
                side: column.side === 'right' ? 'right' : 'left',
                x: Number(column.x),
                width: Number(column.width),
            }));
        const used = new Map();
        const cursors = { left: 0, right: 0 };
        const positions = new Map();
        const overlaps = (x, w, except) => columns.some(column => column !== except
            && x < column.x + column.width + gap && x + w + gap > column.x);

        const createColumn = (side, panelWidth) => {
            const sameSide = columns.filter(column => column.side === side);
            const last = sameSide[sameSide.length - 1];
            let x = side === 'left'
                ? (last ? last.x + last.width + gap : margin)
                : (last ? last.x - panelWidth - gap : width - margin - panelWidth);
            if (x < margin || overlaps(x, panelWidth)) {
                x = Math.max(margin, ...columns.map(column => column.x + column.width + gap));
            }
            const column = { side, x, width: panelWidth };
            columns.push(column);
            return column;
        };

        for (const item of (items || [])) {
            const side = item.side === 'right' ? 'right' : 'left';
            const rawItemW = Number(item.width);
            const rawItemH = Number(item.height);
            // Preserve the panel's natural width.  The fixed panel layer owns
            // horizontal overflow when the viewport cannot contain it.
            const panelWidth = Number.isFinite(rawItemW) && rawItemW > 0 ? Math.max(1, rawItemW) : 1;
            const safeItemH = Number.isFinite(rawItemH) && rawItemH > 0 ? rawItemH : 1;
            const panelHeight = Math.min(safeItemH, height);
            let column;
            let y;
            let guard = columns.length + 16;
            while (guard-- > 0) {
                const sameSide = columns.filter(candidate => candidate.side === side);
                column = sameSide[cursors[side]] || createColumn(side, panelWidth);
                y = used.get(column) || 0;
                const grownWidth = Math.max(column.width, panelWidth);
                const grownX = side === 'right' ? column.x + column.width - grownWidth : column.x;
                const fitsWidth = panelWidth <= column.width
                    || (grownX >= margin && !overlaps(grownX, grownWidth, column));
                if (fitsWidth && y + panelHeight <= height) {
                    column.x = grownX;
                    column.width = grownWidth;
                    break;
                }
                cursors[side] += 1;
            }
            if (!column) {
                column = createColumn(side, panelWidth);
                y = 0;
            }
            positions.set(item.id, {
                left: side === 'right' ? column.x + column.width - panelWidth : column.x,
                top: y,
                width: panelWidth,
                height: panelHeight,
            });
            used.set(column, y + panelHeight + gap);
        }
        const extent = Math.max(width, ...Array.from(positions.values(), p => p.left + p.width + margin));
        return { positions, columns, width: extent };
    },
};

if (typeof module !== 'undefined') module.exports = PanelColumns;
