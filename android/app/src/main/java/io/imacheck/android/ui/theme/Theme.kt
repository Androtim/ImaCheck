package io.imacheck.android.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.imacheck.android.model.CalibratedState

/**
 * Editorial Swiss / Leica color tokens for ImaCheck.
 * Archival warm-paper light mode, matte charcoal dark mode, and restrained semantic verdict inks.
 */
object ImaCheckPalette {
    // Archival Light
    val PaperBg = Color(0xFFF6F5F0)
    val PaperSurface = Color(0xFFFFFFFF)
    val PaperSurfaceSubtle = Color(0xFFECEAE2)
    val PaperInk = Color(0xFF151513)
    val PaperInkMuted = Color(0xFF56554E)
    val PaperOutline = Color(0xFFDDD9CE)

    // Matte Charcoal Dark
    val CharcoalBg = Color(0xFF111110)
    val CharcoalSurface = Color(0xFF181816)
    val CharcoalSurfaceSubtle = Color(0xFF23221F)
    val CharcoalInk = Color(0xFFF2F0EA)
    val CharcoalInkMuted = Color(0xFFB3AFA5)
    val CharcoalOutline = Color(0xFF2E2D29)

    // Restrained Verdict Palette
    val VerdictAi = Color(0xFFB83320)
    val VerdictAiVerified = Color(0xFF992616)
    val VerdictUncertain = Color(0xFFA16207)
    val VerdictReal = Color(0xFF1B6B46)

    // Viewfinder Overlay (Leica optical reticle aesthetic)
    val ViewfinderLine = Color(0xFFF6F5F0)
    val ViewfinderHandleFill = Color(0xFF151513)
    val ViewfinderAccent = Color(0xFFB83320)

    fun forVerdict(state: CalibratedState): Color = when (state) {
        CalibratedState.VERIFIED_AI -> VerdictAiVerified
        CalibratedState.LIKELY_AI -> VerdictAi
        CalibratedState.UNCERTAIN -> VerdictUncertain
        CalibratedState.LIKELY_REAL -> VerdictReal
    }
}

private val EditorialLightColorScheme = lightColorScheme(
    primary = ImaCheckPalette.PaperInk,
    onPrimary = ImaCheckPalette.PaperBg,
    primaryContainer = ImaCheckPalette.PaperSurfaceSubtle,
    onPrimaryContainer = ImaCheckPalette.PaperInk,
    secondary = ImaCheckPalette.PaperInkMuted,
    onSecondary = ImaCheckPalette.PaperSurface,
    secondaryContainer = ImaCheckPalette.PaperSurfaceSubtle,
    onSecondaryContainer = ImaCheckPalette.PaperInk,
    tertiary = ImaCheckPalette.VerdictAi,
    onTertiary = Color.White,
    background = ImaCheckPalette.PaperBg,
    onBackground = ImaCheckPalette.PaperInk,
    surface = ImaCheckPalette.PaperSurface,
    onSurface = ImaCheckPalette.PaperInk,
    surfaceVariant = ImaCheckPalette.PaperSurfaceSubtle,
    onSurfaceVariant = ImaCheckPalette.PaperInkMuted,
    surfaceContainerLowest = ImaCheckPalette.PaperSurface,
    surfaceContainerLow = Color(0xFFFAF9F5),
    surfaceContainer = Color(0xFFF2F0E8),
    surfaceContainerHigh = Color(0xFFEBE8DE),
    surfaceContainerHighest = Color(0xFFE3DFD4),
    outline = ImaCheckPalette.PaperOutline,
    outlineVariant = Color(0xFFE8E5DC),
    error = ImaCheckPalette.VerdictAi,
    onError = Color.White,
)

private val EditorialDarkColorScheme = darkColorScheme(
    primary = ImaCheckPalette.CharcoalInk,
    onPrimary = ImaCheckPalette.CharcoalBg,
    primaryContainer = ImaCheckPalette.CharcoalSurfaceSubtle,
    onPrimaryContainer = ImaCheckPalette.CharcoalInk,
    secondary = ImaCheckPalette.CharcoalInkMuted,
    onSecondary = ImaCheckPalette.CharcoalBg,
    secondaryContainer = ImaCheckPalette.CharcoalSurfaceSubtle,
    onSecondaryContainer = ImaCheckPalette.CharcoalInk,
    tertiary = Color(0xFFD44A36),
    onTertiary = Color.White,
    background = ImaCheckPalette.CharcoalBg,
    onBackground = ImaCheckPalette.CharcoalInk,
    surface = ImaCheckPalette.CharcoalSurface,
    onSurface = ImaCheckPalette.CharcoalInk,
    surfaceVariant = ImaCheckPalette.CharcoalSurfaceSubtle,
    onSurfaceVariant = ImaCheckPalette.CharcoalInkMuted,
    surfaceContainerLowest = Color(0xFF0C0C0B),
    surfaceContainerLow = ImaCheckPalette.CharcoalSurface,
    surfaceContainer = Color(0xFF1E1E1B),
    surfaceContainerHigh = Color(0xFF252420),
    surfaceContainerHighest = Color(0xFF2D2C28),
    outline = ImaCheckPalette.CharcoalOutline,
    outlineVariant = Color(0xFF252420),
    error = Color(0xFFD44A36),
    onError = Color.White,
)

private val EditorialTypography = Typography(
    titleLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 20.sp,
        lineHeight = 26.sp,
        letterSpacing = (-0.3).sp,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp,
        lineHeight = 22.sp,
        letterSpacing = (-0.15).sp,
    ),
    titleSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 14.sp,
        lineHeight = 20.sp,
        letterSpacing = 0.sp,
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 20.sp,
    ),
    bodySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 12.5.sp,
        lineHeight = 18.sp,
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Medium,
        fontSize = 11.5.sp,
        lineHeight = 16.sp,
        letterSpacing = 0.3.sp,
    ),
    labelSmall = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Medium,
        fontSize = 10.5.sp,
        lineHeight = 14.sp,
        letterSpacing = 0.4.sp,
    ),
)

private val EditorialShapes = Shapes(
    extraSmall = RoundedCornerShape(4.dp),
    small = RoundedCornerShape(6.dp),
    medium = RoundedCornerShape(10.dp),
    large = RoundedCornerShape(14.dp),
    extraLarge = RoundedCornerShape(18.dp),
)

@Composable
fun ImaCheckTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit,
) {
    MaterialTheme(
        colorScheme = if (darkTheme) EditorialDarkColorScheme else EditorialLightColorScheme,
        typography = EditorialTypography,
        shapes = EditorialShapes,
        content = content,
    )
}
