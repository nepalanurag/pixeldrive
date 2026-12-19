package com.pixeldrive.agent

import android.service.quicksettings.TileService
import androidx.core.service.quicksettings.TileServiceCompat

class StartTile : TileService() {
    override fun onClick() {
        if (isLocked) unlockAndRun { launch() } else launch()
    }

    private fun launch() {
        TileServiceCompat.startActivityAndCollapse(this, StartWidget.startAction(this))
    }
}
