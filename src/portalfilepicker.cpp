// Portal file picker follows Omacut's xdg-desktop-portal D-Bus pattern (MIT).
#include "portalfilepicker.h"

#include <QDBusConnection>
#include <QDBusInterface>
#include <QDBusReply>
#include <QUrl>
#include <QUuid>
#include <QVariantMap>

PortalFilePicker::PortalFilePicker(QObject *parent) : FilePicker(parent) {}

void PortalFilePicker::pickDirectory(const QString &title,
                                     const QString &startDir,
                                     std::function<void(const QString &)> onPicked) {
    m_callback = std::move(onPicked);
    QDBusConnection bus = QDBusConnection::sessionBus();
    QDBusInterface iface("org.freedesktop.portal.Desktop",
                         "/org/freedesktop/portal/desktop",
                         "org.freedesktop.portal.FileChooser",
                         bus);
    if (!iface.isValid()) {
        if (m_callback)
            m_callback({});
        return;
    }

    const QString token = "nebula_" + QUuid::createUuid().toString(QUuid::Id128).left(12);
    QVariantMap options;
    options.insert("handle_token", token);
    options.insert("directory", true);
    options.insert("multiple", false);
    if (!startDir.isEmpty()) {
        QByteArray pathBytes = startDir.toUtf8();
        pathBytes.append('\0');
        options.insert("current_folder", pathBytes);
    }

    QDBusReply<QDBusObjectPath> reply = iface.call("OpenFile", QString(), title, options);
    if (!reply.isValid()) {
        if (m_callback)
            m_callback({});
        return;
    }

    m_activeRequestPath = reply.value().path();
    bus.connect("org.freedesktop.portal.Desktop",
                m_activeRequestPath,
                "org.freedesktop.portal.Request",
                "Response",
                this,
                SLOT(handleResponse(uint,QVariantMap)));
}

void PortalFilePicker::handleResponse(uint response, const QVariantMap &results) {
    QDBusConnection::sessionBus().disconnect(
        "org.freedesktop.portal.Desktop",
        m_activeRequestPath,
        "org.freedesktop.portal.Request",
        "Response",
        this,
        SLOT(handleResponse(uint,QVariantMap)));
    m_activeRequestPath.clear();

    QString picked;
    if (response == 0) {
        const QStringList uris = results.value("uris").toStringList();
        if (!uris.isEmpty())
            picked = QUrl(uris.first()).toLocalFile();
    }
    auto cb = std::move(m_callback);
    m_callback = nullptr;
    if (cb)
        cb(picked);
}
