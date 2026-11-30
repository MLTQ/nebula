#pragma once

#include "filepicker.h"

#include <QDBusObjectPath>

// Opens native directory picker via org.freedesktop.portal.FileChooser over D-Bus.
class PortalFilePicker : public FilePicker {
    Q_OBJECT
public:
    explicit PortalFilePicker(QObject *parent = nullptr);

    void pickDirectory(const QString &title,
                       const QString &startDir,
                       std::function<void(const QString &)> onPicked) override;

private slots:
    void handleResponse(uint response, const QVariantMap &results);

private:
    QString m_activeRequestPath;
    std::function<void(const QString &)> m_callback;
};
