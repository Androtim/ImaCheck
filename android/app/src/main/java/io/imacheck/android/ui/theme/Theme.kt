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
 * Minimal Squoosh / Apple / One UI color tokens for ImaCheck.
 * Clean pure light (#FFFFFF / #F4F4F5) and deep dark (#0D0D0F / #18181B) surfaces
 * with crisp semantic verdict colors.
 */
object ImaCheckPalette {
    // Light surfaces
    val LightBg = Color(0xFFFFFFFF)
    val LightSurface = Color(0xFFF4F4F5)
    val LightSurfaceHigh = Color(0xFFE4E4E7)
    val LightInk = Color(0xFF09090B)
    val LightInkMuted = Color(0xFF52525B)
    val LightOutline = Color(0xFFE4E4E7)

    // Dark surfaces
    val DarkBg = Color(0xFF0D0D0F)
    val DarkSurface = Color(0xFF18181B)
    val DarkSurfaceHigh = Color(0xFF27272A)
    val DarkInk = Color(0xFFFAFAFA)
    val DarkInkMuted = Color(0xFFA1A1AA)
    val DarkOutline = Color(0xFF27272A)

    // Semantic verdict colors (light / dark)
    val VerdictAiLight = Color(0xFFDC2626)
    val VerdictAiDark = Color(0xFFF87171)
    val VerdictUncertainLight = Color(0xFFD97706)
    val VerdictUncertainDark = Color(0xFFFBBF24)
    val VerdictRealLight = Color(0xFF16A34A)
    val VerdictRealDark = Color(0xFF4ADE80)

    // Camera viewfinder accents
    val ViewfinderLine = Color(0xFFFFFFFF)
    val ViewfinderHandleFill = Color(0xFF09090B)
    val ViewfinderAccent = Color(0xFFDC2626)

    fun forVerdict(state: CalibratedState, darkTheme: Boolean = false): Color = when (state) {
        CalibratedState.VERIFIED_AI, CalibratedState.LIKELY_AI ->
            if (darkTheme) VerdictAiDark else VerdictAiLight
        CalibratedState.UNCERTAIN ->
            if (darkTheme) VerdictUncertainDark else VerdictUncertainLight
        CalibratedState.LIKELY_REAL ->
            if (darkTheme) VerdictRealDark else VerdictRealLight
    }
}

private val MinimalLightColorScheme = lightColorScheme(
    primary = ImaCheckPalette.LightInk,
    onPrimary = Color.White,
    primaryContainer = ImaCheckPalette.LightSurface,
    onPrimaryContainer = ImaCheckPalette.LightInk,
    secondary = ImaCheckPalette.LightInkMuted,
    onSecondary = Color.White,
    secondaryContainer = ImaCheckPalette.LightSurface,
    onSecondaryContainer = ImaCheckPalette.LightInk,
    tertiary = ImaCheckPalette.VerdictAiLight,
    onTertiary = Color.White,
    background = ImaCheckPalette.LightBg,
    onBackground = ImaCheckPalette.LightInk,
    surface = ImaCheckPalette.LightBg,
    onSurface = ImaCheckPalette.LightInk,
    surfaceVariant = ImaCheckPalette.LightSurface,
    onSurfaceVariant = ImaCheckPalette.LightInkMuted,
    surfaceContainerLowest = ImaCheckPalette.LightBg,
    surfaceContainerLow = Color(0xFFFAFAFA),
    surfaceContainer = ImaCheckPalette.LightSurface,
    surfaceContainerHigh = Color(0xFFEEEEF0),
    surfaceContainerHighest = ImaCheckPalette.LightSurfaceHigh,
    outline = ImaCheckPalette.LightOutline,
    outlineVariant = Color(0xFFECECEF),
    error = ImaCheckPalette.VerdictAiLight,
    onError = Color.White,
)

private val MinimalDarkColorScheme = darkColorScheme(
    primary = ImaCheckPalette.DarkInk,
    onPrimary = ImaCheckPalette.DarkBg,
    primaryContainer = ImaCheckPalette.DarkSurfaceHigh,
    onPrimaryContainer = ImaCheckPalette.DarkInk,
    secondary = ImaCheckPalette.DarkInkMuted,
    onSecondary = ImaCheckPalette.DarkBg,
    secondaryContainer = ImaCheckPalette.DarkSurface,
    onSecondaryContainer = ImaCheckPalette.DarkInk,
    tertiary = ImaCheckPalette.VerdictAiDark,
    onTertiary = ImaCheckPalette.DarkBg,
    background = ImaCheckPalette.DarkBg,
    onBackground = ImaCheckPalette.DarkInk,
    surface = ImaCheckPalette.DarkBg,
    onSurface = ImaCheckPalette.DarkInk,
    surfaceVariant = ImaCheckPalette.DarkSurface,
    onSurfaceVariant = ImaCheckPalette.DarkInkMuted,
    surfaceContainerLowest = Color(0xFF09090B),
    surfaceContainerLow = Color(0xFF131316),
    surfaceContainer = ImaCheckPalette.DarkSurface,
    surfaceContainerHigh = Color(0xFF202024),
    surfaceContainerHighest = ImaCheckPalette.DarkSurfaceHigh,
    outline = ImaCheckPalette.DarkOutline,
    outlineVariant = Color(0xFF222226),
    error = ImaCheckPalette.VerdictAiDark,
    onError = ImaCheckPalette.DarkBg,
)

private val MinimalTypography = Typography(
    headlineMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Bold,
        fontSize = 30.sp,
        lineHeight = 36.sp,
        letterSpacing = (-0.6).sp,
    ),
    titleLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 22.sp,
        lineHeight = 28.sp,
        letterSpacing = (-0.35).sp,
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
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.5.sp,
        lineHeight = 20.sp,
    ),
    bodySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 12.5.sp,
        lineHeight = 18.sp,
    ),
    labelLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 14.sp,
        lineHeight = 20.sp,
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        lineHeight = 16.sp,
    ),
    labelSmall = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Medium,
        fontSize = 11.sp,
        lineHeight = 15.sp,
    ),
)

private val MinimalShapes = Shapes(
    extraSmall = RoundedCornerShape(8.dp),
    small = RoundedCornerShape(12.dp),
    medium = RoundedCornerShape(16.dp),
    large = RoundedCornerShape(20.dp),
    extraLarge = RoundedCornerShape(24.dp),
)

@Composable
fun ImaCheckTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit,
) {
    MaterialTheme(
        colorScheme = if (darkTheme) MinimalDarkColorScheme else MinimalLightColorScheme,
        typography = MinimalTypography,
        shapes = MinimalShapes,
        content = content,
    )
}
