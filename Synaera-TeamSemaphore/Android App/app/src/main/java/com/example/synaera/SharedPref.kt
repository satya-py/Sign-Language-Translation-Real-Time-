package com.example.synaera

import android.app.Activity
import android.content.Context
import android.content.SharedPreferences

class SharedPref private constructor() {

    fun setIsFirstLaunchToFalse() {
        editor!!.putBoolean(IS_FIRST_LAUNCH, false)
        editor!!.commit()
    }

    fun isFirstLaunch() : Boolean {
        return sharedPreferences!!.getBoolean(IS_FIRST_LAUNCH, true)
    }

    fun getServerIp(): String {
        return sharedPreferences!!.getString(SERVER_IP, DEFAULT_SERVER_IP) ?: DEFAULT_SERVER_IP
    }

    fun setServerIp(ip: String) {
        editor!!.putString(SERVER_IP, ip)
        editor!!.commit()
    }

    fun getServerPort(): Int {
        val stored = sharedPreferences!!.getString(SERVER_PORT, DEFAULT_SERVER_PORT.toString())
        return stored?.toIntOrNull() ?: DEFAULT_SERVER_PORT
    }

    fun setServerPort(port: Int) {
        editor!!.putString(SERVER_PORT, port.toString())
        editor!!.commit()
    }

    companion object {
        private val sharedPref = SharedPref()
        private var sharedPreferences: SharedPreferences? = null
        private var editor: SharedPreferences.Editor? = null
        private val IS_FIRST_LAUNCH = "is_first_launch"
        private val SERVER_IP = "server_ip"
        private val SERVER_PORT = "server_port"

        // The translation server's address, editable on the Profile screen so the
        // app can be pointed at any machine running the backend without rebuilding.
        // 10.0.2.2 is how the Android emulator reaches the host machine's localhost;
        // a real phone needs the server PC's LAN IP instead.
        private const val DEFAULT_SERVER_IP = "10.0.2.2"
        private const val DEFAULT_SERVER_PORT = 5000

        @Synchronized
        fun getInstance(context: Context): SharedPref {

            if (sharedPreferences == null) {
                sharedPreferences = context.getSharedPreferences(context.packageName, Activity.MODE_PRIVATE)
                editor = sharedPreferences!!.edit()
            }

            return sharedPref
        }
    }
}