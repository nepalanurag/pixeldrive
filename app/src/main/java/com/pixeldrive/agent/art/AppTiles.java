// PixelDrive setup artwork.
// SPDX-License-Identifier: Apache-2.0
package com.pixeldrive.agent.art;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RadialGradient;
import android.graphics.Shader;

/** Print for both sides of the orbiting tiles. One transparent 4 by 2 texture, built once per context. */
final class AppTiles {
    private static final int SIZE = 192;
    private static final int RED = 0xffea4335, YELLOW = 0xfffbbc04, GREEN = 0xff34a853, BLUE = 0xff4285f4;
    private static final int WHITE = 0xffffffff;
    private final Bitmap print = Bitmap.createBitmap(SIZE * 4, SIZE * 2, Bitmap.Config.ARGB_8888);
    private final Canvas canvas = new Canvas(print);
    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);

    static Bitmap atlas() {
        AppTiles tiles = new AppTiles();
        for (int i = 0; i < AppOrbit.COUNT; i++) {
            tiles.canvas.save();
            tiles.canvas.translate(i % 4 * SIZE, i / 4 * SIZE);
            tiles.canvas.scale(SIZE / 100f, SIZE / 100f);
            tiles.draw(i);
            tiles.canvas.restore();
        }
        return tiles.print;
    }

    private Paint ink(int color) { paint.setColor(color); return paint; }

    private void polygon(int color, float... points) {
        Path path = new Path();
        path.moveTo(points[0], points[1]);
        for (int i = 2; i < points.length; i += 2) path.lineTo(points[i], points[i+1]);
        path.close();
        canvas.drawPath(path, ink(color));
    }

    private void draw(int index) {
        switch (index) {
            case 0 -> { // Instagram
                paint.setShader(new RadialGradient(30, 94, 87,
                    new int[]{0xffffdf64, 0xfffe6a20, 0xffed0055, 0xffbb19ae, 0xff5c4cdb},
                    new float[]{0, .29f, .54f, .8f, 1}, Shader.TileMode.CLAMP));
                canvas.drawRoundRect(14,14,86,86,19,19,paint);
                paint.setShader(null);
                paint.setStyle(Paint.Style.STROKE);
                paint.setStrokeWidth(5);
                canvas.drawRoundRect(25,25,75,75,15,15,ink(WHITE));
                canvas.drawCircle(50,50,12,paint);
                paint.setStyle(Paint.Style.FILL);
                canvas.drawCircle(65,35,3.4f,paint);
            }
            case 1 -> { // Chrome
                canvas.drawCircle(50,50,36,ink(RED));
                canvas.drawArc(14,14,86,86,-30,120,true,ink(YELLOW));
                canvas.drawArc(14,14,86,86,90,120,true,ink(GREEN));
                polygon(YELLOW,50,31,80,31,66,60,50,50);
                polygon(GREEN,33,59,50,69,50,86);
                canvas.drawCircle(50,50,18,ink(WHITE));
                canvas.drawCircle(50,50,15,ink(0xff1a73e8));
            }
            case 2 -> { // Google Docs
                Path page = new Path();
                page.moveTo(28,13);
                page.lineTo(57,13);
                page.lineTo(78,34);
                page.lineTo(78,81);
                page.quadTo(78,87,72,87);
                page.lineTo(28,87);
                page.quadTo(22,87,22,81);
                page.lineTo(22,19);
                page.quadTo(22,13,28,13);
                page.close();
                canvas.drawPath(page,ink(BLUE));
                polygon(0xff1967d2,57,13,78,34,57,34);
                canvas.drawRect(34,45,66,49,ink(WHITE));
                canvas.drawRect(34,55,66,59,paint);
                canvas.drawRect(34,65,57,69,paint);
            }
            case 3 -> { // WhatsApp
                canvas.drawCircle(50,49,35,ink(0xff20c968));
                polygon(0xff20c968, 21,64, 14,86, 38,80);
                Path phone = new Path();
                phone.moveTo(32,31);
                phone.quadTo(36,27,41,31);
                phone.lineTo(46,42);
                phone.quadTo(46,44,41,48);
                phone.quadTo(44,55,54,59);
                phone.lineTo(59,53);
                phone.quadTo(61,52,71,58);
                phone.cubicTo(72,65,65,70,58,68);
                phone.cubicTo(42,65,20,43,32,31);
                canvas.drawPath(phone,ink(WHITE));
            }
            case 4 -> { // Gmail
                canvas.drawRoundRect(11,22,28,78,4,4,ink(BLUE));
                canvas.drawRoundRect(72,22,89,78,4,4,ink(GREEN));
                polygon(RED,11,27,23,23,50,43,77,23,89,27,89,36,50,65,11,36);
                polygon(0xffc5221f,11,36,11,26,15,22,22,22,28,27,28,49);
                polygon(YELLOW,72,49,72,27,78,22,85,22,89,26,89,36);
            }
            case 5 -> { // Maps
                Path pin = new Path();
                pin.moveTo(50,89);
                pin.cubicTo(48,89,43,76,39,71);
                pin.cubicTo(31,60,21,51,21,39);
                pin.cubicTo(21,1,79,1,79,39);
                pin.cubicTo(79,51,69,60,61,71);
                pin.cubicTo(57,76,52,89,50,89);
                pin.addCircle(50,39,10,Path.Direction.CW);
                pin.setFillType(Path.FillType.EVEN_ODD);
                canvas.clipPath(pin);
                canvas.drawColor(GREEN);
                polygon(BLUE,10,45,43,4,67,4,20,68);
                polygon(YELLOW,15,78,75,0,90,0,28,80);
                polygon(RED,11,1,69,1,49,27,10,62);
                polygon(0xff1a73e8,12,1,28,1,50,27,29,55,12,48);
            }
            case 6 -> { // Tinder
                Path flame = new Path();
                flame.moveTo(43,12);
                flame.cubicTo(65,19,82,39,82,56);
                flame.cubicTo(82,75,68,87,50,87);
                flame.cubicTo(31,87,18,74,18,57);
                flame.cubicTo(18,47,22,37,30,31);
                flame.quadTo(30,39,34,44);
                flame.cubicTo(44,37,46,23,43,12);
                flame.close();
                paint.setShader(new LinearGradient(31,83,71,23,0xfffd267a,0xffff7854,Shader.TileMode.CLAMP));
                canvas.drawPath(flame,paint);
                paint.setShader(null);
            }
            case 7 -> { // YouTube
                canvas.drawRoundRect(13,24,87,76,13,13,ink(0xffff0025));
                polygon(WHITE,43,38,64,50,43,62);
            }
        }
    }
}
