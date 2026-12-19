package com.pixeldrive.agent.agent

import android.annotation.SuppressLint
import android.app.appfunctions.AppFunctionException
import android.app.appfunctions.AppFunctionManager
import android.app.appfunctions.AppFunctionMetadata
import android.app.appfunctions.AppFunctionSearchSpec
import android.app.appfunctions.ExecuteAppFunctionRequest
import android.app.appfunctions.ExecuteAppFunctionResponse
import android.app.appsearch.GenericDocument
import android.content.Context
import android.os.Build
import android.os.CancellationSignal
import android.os.OutcomeReceiver
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/**
 * Android 17 AppFunctions bridge (local IPC, no network).
 *
 * AppFunctions give Tier 1B an intent/UI-update-immune path when an app exposes
 * a typed function (for example "create note" or "start timer"). Calls are only
 * attempted for packages allowed by the non-LLM security guardrails. Models
 * may propose an `app_function` action; the runtime still requires the manual
 * confirmation gate before execution.
 */
class AppFunctionsBridge(private val context: Context) {
    data class FunctionInfo(val packageName: String, val functionIdentifier: String, val schemaName: String?)
    data class Result(val ok: Boolean, val message: String)

    private val manager: AppFunctionManager? by lazy {
        if (Build.VERSION.SDK_INT >= 37) {
            runCatching { context.getSystemService(AppFunctionManager::class.java) }.getOrNull()
        } else null
    }

    val isSupported: Boolean get() = manager != null

    private fun callbackExecutor() = Executors.newSingleThreadExecutor { r ->
        Thread(r, "appfunctions-cb").apply { isDaemon = true }
    }

    /** Lists app functions exposed by [packageName]. */
    @SuppressLint("NewApi")
    fun list(packageName: String, timeoutMs: Long = 1500L): List<FunctionInfo> {
        val mgr = manager ?: return emptyList()
        if (SecurityGuardrails.isDeniedPackage(packageName)) return emptyList()
        val out = AtomicReference<List<FunctionInfo>>(emptyList())
        val latch = CountDownLatch(1)
        val executor = callbackExecutor()
        try {
            val spec = AppFunctionSearchSpec.Builder().setPackageNames(setOf(packageName)).build()
            mgr.searchAppFunctions(spec, executor, object : OutcomeReceiver<List<AppFunctionMetadata>, Exception> {
                override fun onResult(result: List<AppFunctionMetadata>) {
                    out.set(result.mapNotNull { meta ->
                        val name = meta.name
                        FunctionInfo(
                            packageName = name.packageName,
                            functionIdentifier = name.functionIdentifier,
                            schemaName = null,
                        )
                    })
                    latch.countDown()
                }

                override fun onError(error: Exception) {
                    latch.countDown()
                }
            })
            latch.await(timeoutMs, TimeUnit.MILLISECONDS)
        } catch (_: Exception) {
        } finally {
            executor.shutdownNow()
        }
        return out.get()
    }

    /** Executes one app function synchronously (called from an IO dispatcher). */
    @SuppressLint("NewApi")
    fun execute(
        targetPackage: String,
        functionIdentifier: String,
        params: Map<String, String> = emptyMap(),
        timeoutMs: Long = 5000L,
    ): Result {
        val mgr = manager ?: return Result(false, "AppFunctions require Android 17.")
        if (SecurityGuardrails.isDeniedPackage(targetPackage)) {
            return Result(false, "Blocked by security guardrails.")
        }
        if (targetPackage.isBlank() || functionIdentifier.isBlank()) return Result(false, "Invalid app function.")
        val out = AtomicReference<Result>(Result(false, "No response from app function."))
        val latch = CountDownLatch(1)
        val executor = callbackExecutor()
        try {
            val builder = GenericDocument.Builder<GenericDocument.Builder<*>>("system", "params", "AppFunctionParams")
            for ((k, v) in params.entries.take(16)) {
                if (k.isNotBlank() && k.length <= 64) builder.setPropertyString(k, v.take(512))
            }
            val doc = builder.build()
            val request = ExecuteAppFunctionRequest.Builder(targetPackage, functionIdentifier)
                .setParameters(doc)
                .build()
            mgr.executeAppFunction(
                request,
                executor,
                CancellationSignal(),
                object : OutcomeReceiver<ExecuteAppFunctionResponse, AppFunctionException> {
                    override fun onResult(response: ExecuteAppFunctionResponse) {
                        val resultDoc = runCatching { response.resultDocument }.getOrNull()
                        val value = resultDoc?.let { d ->
                            runCatching { d.getPropertyString(ExecuteAppFunctionResponse.PROPERTY_RETURN_VALUE) }
                                .getOrNull()?.takeIf { it.isNotBlank() }
                        } ?: resultDoc?.toString()?.take(1000) ?: "Done"
                        out.set(Result(true, value.take(1000)))
                        latch.countDown()
                    }

                    override fun onError(error: AppFunctionException) {
                        out.set(Result(false, error.errorMessage?.take(240) ?: "App function failed."))
                        latch.countDown()
                    }
                }
            )
            latch.await(timeoutMs, TimeUnit.MILLISECONDS)
        } catch (e: Exception) {
            out.set(Result(false, e.javaClass.simpleName))
        } finally {
            executor.shutdownNow()
        }
        return out.get()
    }
}
