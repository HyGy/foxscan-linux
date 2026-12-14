// Dark theme of fox-studio (look of the factory JMStudio) and the glyph icons drawn with QPainter (no resource files).
#pragma once
#include <QColor>
#include <QIcon>
#include <QString>

namespace fox::studio {

namespace colors {
inline const QColor kBg(0x25, 0x25, 0x25), kPanel(0x2b, 0x2b, 0x2b), kPanelLight(0x33, 0x33, 0x33), kText(0xc8, 0xc8, 0xc8),
    kTextDim(0x8a, 0x8a, 0x8a), kAccent(0x5a, 0x7d, 0xff), kExcellent(106, 136, 255), kProblem(255, 26, 168),
    kViewport(0x5e, 0x5e, 0x5e);
}

QString darkStyleSheet();

// Colour of a scan (list swatch and "scan colour" viewport mode): a fixed palette indexed by the scan id.
QColor scanSwatch(int scanId);

enum class Glyph { Fit, Select, Lasso, Laptop, Trash, AddScan, Ruler, Box, Checker, Mouse, Import, Export, Copy, Eye, EyeOff, Undo, Redo, Link, Align };
QIcon glyphIcon(Glyph g, const QColor& c = QColor(0xb4, 0xb4, 0xb4), int size = 28);

}  // namespace fox::studio
