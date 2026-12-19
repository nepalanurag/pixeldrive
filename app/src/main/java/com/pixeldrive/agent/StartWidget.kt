package com.pixeldrive.agent

import android.app.PendingIntent
import android.appwidget.AppWidgetManager
import android.appwidget.AppWidgetProvider
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.util.Log
import android.view.View
import android.widget.RemoteViews
import androidx.core.service.quicksettings.PendingIntentActivityWrapper
import com.pixeldrive.agent.system.PixelDriveForeground

class StartWidget : AppWidgetProvider() {
    companion object {
        // Absent until a session completes, true until the next visit, then false for good.
        private const val OFFER = "widget_offer"

        internal fun sessionCompleted(context: Context) {
            val setup = context.getSharedPreferences("setup", Context.MODE_PRIVATE)
            if (!setup.contains(OFFER)) setup.edit().putBoolean(OFFER, true).apply()
        }

        internal fun takeOffer(context: Context, setup: SharedPreferences): Boolean {
            if (!setup.getBoolean(OFFER, false)) return false
            setup.edit().putBoolean(OFFER, false).apply()
            val manager = AppWidgetManager.getInstance(context)
            return manager.isRequestPinAppWidgetSupported &&
                manager.getAppWidgetIds(ComponentName(context, StartWidget::class.java)).isEmpty()
        }

        internal fun requestPin(context: Context, setup: SharedPreferences): Boolean {
            setup.edit().putBoolean(OFFER, false).apply()
            val manager = AppWidgetManager.getInstance(context)
            return manager.isRequestPinAppWidgetSupported &&
                manager.requestPinAppWidget(ComponentName(context, StartWidget::class.java), null, null)
        }

        internal fun refresh(context: Context) {
            try {
                val provider = ComponentName(context, StartWidget::class.java)
                AppWidgetManager.getInstance(context).updateAppWidget(provider, views(context))
            } catch (e: RuntimeException) {
                // The launcher must never prevent a session from starting or stopping.
                Log.w("PixelDrive", "Could not update the home screen widget", e)
            }
        }

        internal fun startIntent(context: Context): PendingIntent = checkNotNull(startAction(context).pendingIntent)

        internal fun startAction(context: Context): PendingIntentActivityWrapper {
            val start = Intent().setClassName(context, "${context.packageName}.WidgetStart")
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            return PendingIntentActivityWrapper(context, 0, start, 0, /* isMutable = */ false)
        }

        internal fun views(context: Context, live: Boolean = PixelDriveForeground.active != null): RemoteViews {
            val tap = if (live) null else startIntent(context)
            return RemoteViews(context.packageName, R.layout.start_widget).apply {
                // The launcher can reuse the same view. Hide the whole button and clear its action.
                setViewVisibility(R.id.widget_start, if (live) View.INVISIBLE else View.VISIBLE)
                setContentDescription(R.id.widget_start, if (live) null else context.getString(R.string.widget_name))
                setOnClickPendingIntent(R.id.widget_start, tap)
            }
        }
    }

    override fun onUpdate(context: Context, manager: AppWidgetManager, ids: IntArray) {
        manager.updateAppWidget(ids, views(context))
    }
}
